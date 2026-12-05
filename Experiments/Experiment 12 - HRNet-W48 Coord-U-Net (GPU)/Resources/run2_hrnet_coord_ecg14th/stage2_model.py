import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import numpy as np

import timm
# from timm.models.convnext import *
from timm.models.resnet import *

import matplotlib.pyplot as plt
import matplotlib
# matplotlib.use('TkAgg')

# from config import *

########################################################################################
# BatchNorm -> GroupNorm conversion helpers (for stable training at small batch sizes)

def choose_gn_groups(num_channels: int, requested_groups: int = 32) -> int:
	"""
	Return a valid number of groups for GroupNorm that divides num_channels.
	Falls back to smaller values if requested_groups doesn't divide evenly.
	"""
	if num_channels % requested_groups == 0:
		return requested_groups
	# Try common divisors in descending order
	for g in [16, 8, 4, 2, 1]:
		if num_channels % g == 0:
			return g
	return 1


def replace_bn_with_gn(module: nn.Module, gn_groups: int = 32) -> nn.Module:
	"""
	Recursively replace all nn.BatchNorm2d layers with nn.GroupNorm.
	Copies weight/bias from BN to GN if they exist.
	Returns the modified module (in-place modification).
	"""
	for name, child in module.named_children():
		if isinstance(child, nn.BatchNorm2d):
			num_channels = child.num_features
			groups = choose_gn_groups(num_channels, gn_groups)
			gn = nn.GroupNorm(num_groups=groups, num_channels=num_channels, affine=True)
			# Copy weight and bias if present
			if child.weight is not None:
				gn.weight.data.copy_(child.weight.data)
			if child.bias is not None:
				gn.bias.data.copy_(child.bias.data)
			setattr(module, name, gn)
		else:
			replace_bn_with_gn(child, gn_groups)
	return module


########################################################################################
# unet decoder

class MyCoordDecoderBlock(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=2,
			dropout=0.0,
	):
		super().__init__()
		self.scale = scale
		self.conv1 = nn.Sequential(
			nn.Conv2d(in_channel + skip_channel+2, out_channel, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_channel),
			nn.ReLU(inplace=True),
		)
		self.attention1 = nn.Identity()
		self.conv2 = nn.Sequential(
			nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_channel),
			nn.ReLU(inplace=True),
		)
		self.attention2 = nn.Identity()
		# Spatial dropout for regularization (prevents overfitting)
		self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

	def forward(self, x, skip=None):
		# Interpolate to match skip connection's exact size to handle non-divisible dimensions
		if skip is not None:
			target_h, target_w = skip.shape[2], skip.shape[3]
			x = F.interpolate(x, size=(target_h, target_w), mode='nearest')
			x = torch.cat([x, skip], dim=1)
			x = self.attention1(x)
		else:
			x = F.interpolate(x, scale_factor=self.scale, mode='nearest')


		#------------
		b, c, h, w = x.shape
		coordx, coordy = torch.meshgrid(
			torch.linspace(-2, 2, w, dtype=x.dtype, device=x.device),
			torch.linspace(-2, 2, h, dtype=x.dtype, device=x.device),
			indexing='xy'
		)
		coordxy = torch.stack([coordx, coordy], dim=1).reshape(1,2,h,w).repeat(b,1,1,1)
		x = torch.cat([x, coordxy], dim=1)
		#------------

		x = self.conv1(x)
		x = self.conv2(x)
		x = self.dropout(x)  # Apply dropout after conv2
		x = self.attention2(x)
		return x


class MyCoordUnetDecoder(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=[2, 2, 2, 2],
			use_checkpointing=False,
			checkpoint_ratio=1.0,
			dropout=0.0
	):
		"""
		Args:
			checkpoint_ratio: float in [0.0, 1.0]. Fraction of decoder blocks to checkpoint.
			                  1.0 = all blocks, 0.5 = first half, 0.0 = none
			dropout: float in [0.0, 1.0]. Spatial dropout probability for regularization.
		"""
		super().__init__()
		self.center = nn.Identity()
		self.use_checkpointing = use_checkpointing
		self.checkpoint_ratio = checkpoint_ratio

		i_channel = [in_channel, ] + out_channel[:-1]
		s_channel = skip_channel
		o_channel = out_channel
		block = [
			MyCoordDecoderBlock(i, s, o, sc, dropout=dropout)
			for i, s, o, sc in zip(i_channel, s_channel, o_channel, scale)
		]
		self.block = nn.ModuleList(block)
		
		# Pre-compute which blocks to checkpoint based on ratio
		num_blocks = len(self.block)
		num_to_checkpoint = int(num_blocks * checkpoint_ratio)
		self.checkpoint_block_indices = set(range(num_to_checkpoint))

	def forward(self, feature, skip):
		d = self.center(feature)
		decode = []
		for i, block in enumerate(self.block):
			if 0:
				print(i, d.shape, skip[i].shape if skip[i] is not None else 'none')
				print(block.conv1[0])
				print('')
			s = skip[i]
			
			# Checkpoint only if enabled AND this block is in the checkpoint set
			should_checkpoint = (
				self.use_checkpointing and 
				self.training and 
				i in self.checkpoint_block_indices
			)
			
			if should_checkpoint:
				# Use gradient checkpointing for memory efficiency
				# Note: checkpoint requires input tensors to have requires_grad=True
				# If s is None, checkpoint handles it as a non-tensor arg.
				d = checkpoint.checkpoint(block, d, s, use_reentrant=False)
			else:
				d = block(d, s)
				
			decode.append(d)
		last = d
		return last, decode


class UpSampleDeconv(nn.Module):
	def __init__(self, in_ch, mid_ch):
		super().__init__()
		self.up1 = nn.ConvTranspose2d(in_ch, mid_ch, kernel_size=2, stride=2)  # s/4 -> s/2
		self.blk = nn.Sequential(
			nn.Conv2d(mid_ch, mid_ch, 3, padding=1),
			nn.BatchNorm2d(mid_ch),
			nn.ReLU(inplace=True),
		)
		# self.up2 = nn.ConvTranspose2d(mid_ch, mid_ch, kernel_size=2, stride=2)  # s/2 -> s/1

	def forward(self, x):
		x = self.up1(x)
		x = self.blk(x)
		# x = self.up2(x)
		return x


def encode_with_convnext(e, x, use_checkpointing=False, checkpoint_ratio=1.0):
	"""
	Args:
		checkpoint_ratio: float in [0.0, 1.0]. Fraction of encoder stages to checkpoint.
		                  1.0 = all stages, 0.5 = first 2 stages, 0.0 = none
	"""
	# x 256
	encode = []
	x = e.stem(x)  # 64
	
	num_stages = 4
	num_to_checkpoint = int(num_stages * checkpoint_ratio)
	
	for i in range(num_stages):
		should_checkpoint = use_checkpointing and e.training and (i < num_to_checkpoint)
		
		if should_checkpoint:
			x = checkpoint.checkpoint(e.stages[i], x, use_reentrant=False)
		else:
			x = e.stages[i](x)
		encode.append(x)
		
	return encode


def encode_with_resnet(e, x, use_checkpointing=False, checkpoint_ratio=1.0):
	"""
	Args:
		checkpoint_ratio: float in [0.0, 1.0]. Fraction of encoder layers to checkpoint.
		                  1.0 = all layers, 0.5 = first 2 layers, 0.0 = none
	"""
	# x 256

	encode = []
	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	# x = e.maxpool(x)
	
	layers = [e.layer1, e.layer2, e.layer3, e.layer4]
	num_layers = len(layers)
	num_to_checkpoint = int(num_layers * checkpoint_ratio)
	
	for i, layer in enumerate(layers):
		should_checkpoint = use_checkpointing and e.training and (i < num_to_checkpoint)
		
		if should_checkpoint:
			x = checkpoint.checkpoint(layer, x, use_reentrant=False)
		else:
			x = layer(x)
		encode.append(x)
		
	return encode


def encode_with_hrnet(e, x, use_checkpointing=False, checkpoint_ratio=1.0):
	"""
	Extract features from HRNet backbone using native parallel branches.
	Returns the raw multi-resolution outputs that preserve high-res information.
	
	Args:
		checkpoint_ratio: float in [0.0, 1.0]. Fraction of encoder stages to checkpoint.
		                  1.0 = all stages, 0.5 = first 2-3 stages, 0.0 = none
	"""
	# Extract features from HRNet stages
	# Stage 1: initial conv layers
	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	x = e.conv2(x)
	x = e.bn2(x)
	x = e.act2(x)
	x = e.layer1(x)  # Bottleneck layer
	
	# Stage 2: first multi-resolution stage (2 branches)
	x_list = []
	for i in range(2):
		if e.transition1[i] is not None:
			x_list.append(e.transition1[i](x))
		else:
			x_list.append(x)
	y_list = e.stage2(x_list)
	
	# Stage 3: second multi-resolution stage (3 branches)
	x_list = []
	for i in range(3):
		if i < len(y_list):
			# Keep existing branch
			x_list.append(y_list[i])
		else:
			# New branch created from last branch of previous stage
			if e.transition2[i] is not None:
				x_list.append(e.transition2[i](y_list[-1]))
	y_list = e.stage3(x_list)
	
	# Stage 4: final multi-resolution stage (4 branches)
	x_list = []
	for i in range(4):
		if i < len(y_list):
			# Keep existing branch
			x_list.append(y_list[i])
		else:
			# New branch created from last branch of previous stage
			if e.transition3[i] is not None:
				x_list.append(e.transition3[i](y_list[-1]))
	y_list = e.stage4(x_list)
	
	# Return the 4 parallel branch outputs with native HRNet channels:
	# [18, 36, 72, 144] channels at [/4, /8, /16, /32] resolutions
	encode = y_list
	return encode


#####################################################
'''
usage:
- one ECG image has 13 lead signal series 
- input image 1x3xHxW
- truth series CxL (C=13)
- truth pixel 1xCxHxW (C=13)
- truth series mask CxL (C=13) (we have missing values from ecg machine)
- truth pixel mask 1xCxHxW (C=13)

coord = torch.arange(H)
y0 = torch.tensor([13 y0 values)] #zero mv line
pixel_to_mV = 1/(2*39.348837209302324)  


probability = UNET(rectified ECG image)  #softmax per pixel for 13+1 class, 1 is for background
#probability is 1x(C+1)xHxW

msel_loss, snr_loss = regression_loss(
	probability, coord, truth_series, truth_series_mask,
	y0,  
	pixel_to_mV
)
js_loss = regularize_loss(probability, truth_pixel, truth_pixel_mask)

'''


# direct regression loss from mask probability
def normalize_prob(x, dim=2, eps=1e-8):
	# Ensure proper distributions that sum to 1 along `dim`
	s = x.sum(dim=dim, keepdim=True)
	return x / (s + eps)


def js_divergence(p, q, dim=-1, eps=1e-8):
	"""
	p, q: probability tensors (already normalized along `dim`)
	Returns JS divergence reduced over `dim` (keeps other dims).
	"""
	m = 0.5 * (p + q)
	kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=dim)
	kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=dim)
	return 0.5 * (kl_pm + kl_qm)


# Jensen-Shannon divergence
def regularize_loss(probability, truth):
	EPS = 1e-6

	B, C, H, W = probability.shape

	p = normalize_prob(probability, dim=2, eps=EPS)
	q = normalize_prob(truth, dim=2, eps=EPS)
	js = js_divergence(p, q, dim=2, eps=EPS)  # B,C,W summed over `dim`

	#valid = mask.any(dim=2).to(js.dtype)  # (B,C,W)
	#js_loss = (js * valid).sum() / (valid.sum() + EPS)
	js_loss = js.mean()
	return js_loss


# ---------------------------------------------------------



def F_snr(
	predict, truth
):
	eps = 1e-7
	signal = (truth ** 2).sum()
	noise = ((predict - truth) ** 2).sum()
	snr = signal / (noise + eps)
	snr_db = 10 * torch.log10(snr + eps)
	snr_loss = -snr_db.mean()
	return snr_loss

# Right now SNR is per-sample scalar; good for a metric but not a loss.
# total_loss = msel_loss + 0.01 * snr_loss


def prob_to_series(p, L=None):
	# p: (B,1,H,W)  ->  mu_y: (B,1,W) in pixel units [0..H-1]
	B, _, H, W = p.shape
	y = torch.linspace(0, H - 1, H, device=p.device).view(1, 1, H, 1)
	s = (p * y).sum(dim=2, keepdim=True)  # (B,1,1,W)
	series = s.squeeze(2)  # (B,1,W)
	if L is not None:
		series = F.interpolate(series, size=L, mode='linear', align_corners=False)

	return series


def prob_to_series_by_max(p, L=None):
	B, _, H, W = p.shape
	series = p.argmax(dim=2, keepdim=False)
	if L is not None:
		series = F.interpolate(series.float(), size=L, mode='linear', align_corners=False)
	return series

def prob_to_series_by_max1(p, L=None):
	B, _, H, W = p.shape
	#series = p.argmax(dim=2, keepdim=False)
	p = p**5
	y = torch.linspace(0, H - 1, H, device=p.device).view(1, 1, H, 1)
	series = (p * y).sum(dim=2, keepdim=False)/ (p).sum(dim=2, keepdim=False) # (B,1,1,W)

	if L is not None:
		series = F.interpolate(series.float(), size=L, mode='linear', align_corners=False)
	return series

###############################################################################3
NUM_LEAD = 13

#
class Net(nn.Module):
	def __init__(
		self, 
		pretrained=True, 
		norm_type='batch', 
		gn_groups=32, 
		use_checkpointing=False,
		checkpoint_mode='full',
		checkpoint_ratio=1.0,
		decoder_dropout=0.0
	):
		"""
		Args:
			pretrained: whether to use pretrained encoder weights
			norm_type: 'batch' for BatchNorm2d, 'group' for GroupNorm (stable at small batch sizes)
			gn_groups: number of groups for GroupNorm (ignored if norm_type='batch')
			use_checkpointing: whether to use gradient checkpointing to save memory (legacy, use checkpoint_mode)
			checkpoint_mode: controls where checkpointing is applied:
				- 'off': no checkpointing (fastest, most memory)
				- 'encoder': only checkpoint encoder layers
				- 'decoder': only checkpoint decoder blocks  
				- 'full': checkpoint both encoder and decoder (most memory efficient, slowest)
				- 'partial': use checkpoint_ratio to control fraction of layers to checkpoint
			checkpoint_ratio: float in [0.0, 1.0], fraction of layers to checkpoint when mode='partial'
				            Applied to both encoder and decoder. 0.5 = checkpoint first half of layers.
			decoder_dropout: float in [0.0, 1.0], spatial dropout probability in decoder for regularization
		"""
		super(Net, self).__init__()
		self.max_shift_px = 3
		self.norm_type = norm_type
		self.gn_groups = gn_groups
		
		# Handle legacy use_checkpointing parameter
		if use_checkpointing and checkpoint_mode == 'full':
			# Legacy behavior: if use_checkpointing=True, default to 'full' mode
			pass
		elif use_checkpointing and checkpoint_mode == 'off':
			# use_checkpointing=True overrides checkpoint_mode='off' for backward compat
			checkpoint_mode = 'full'
		
		self.checkpoint_mode = checkpoint_mode
		self.checkpoint_ratio = checkpoint_ratio
		
		# Determine encoder and decoder checkpointing based on mode
		self._encoder_checkpointing = checkpoint_mode in ('encoder', 'full', 'partial')
		self._decoder_checkpointing = checkpoint_mode in ('decoder', 'full', 'partial')
		
		# Compute effective ratios
		if checkpoint_mode == 'partial':
			self._encoder_ratio = checkpoint_ratio
			self._decoder_ratio = checkpoint_ratio
		else:
			# For non-partial modes, use 1.0 (all layers) if enabled
			self._encoder_ratio = 1.0 if self._encoder_checkpointing else 0.0
			self._decoder_ratio = 1.0 if self._decoder_checkpointing else 0.0

		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		# arch = 'convnext_tiny.fb_in22k' #
		# arch = 'convnext_small.fb_in22k'
		#arch = 'resnet10t.c3_in1k'
		# arch = 'resnet18d.ra4_e3600_r224_in1k'
		# arch = 'resnet34.a3_in1k'
		# arch = 'hrnet_w18.ms_aug_in1k'
		# arch = 'hrnet_w32.ms_in1k'
		arch = 'hrnet_w48.ms_in1k'

		encoder_dim = {
			'resnet18d.ra4_e3600_r224_in1k': [64, 128, 256, 512],
			'resnet10t.c3_in1k': [64, 128, 256, 512],
			'resnet34.a3_in1k': [64, 128, 256, 512],
			'hrnet_w18.ms_aug_in1k': [18, 36, 72, 144],  # HRNet-W18 native parallel branch channels
			'hrnet_w32.ms_in1k': [32, 64, 128, 256],     # HRNet-W32 native parallel branch channels
			'hrnet_w48.ms_in1k': [48, 96, 192, 384],     # HRNet-W48 native parallel branch channels
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768],  # 96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024],  # 96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32]
		# self.upby2 = UpSampleDeconv(decoder_dim[-1],decoder_dim[-1])

		# Create encoder - HRNet uses standard mode to access parallel branches
		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)
		
		# Enable gradient checkpointing for encoder's internal blocks (timm feature)
		# Note: This is separate from our manual layer-level checkpointing
		# HRNet doesn't support set_grad_checkpointing, so skip for HRNet
		if self._encoder_checkpointing and 'hrnet' not in arch:
			self.encoder.set_grad_checkpointing(True)

		self.decoder = MyCoordUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1] + [0],
			out_channel=decoder_dim,
			scale=[2, 2, 2, 2],
			use_checkpointing=self._decoder_checkpointing,
			checkpoint_ratio=self._decoder_ratio,
			dropout=decoder_dropout
		)
		
		# HRNet needs one extra 2x upsample to reach full resolution
		# HRNet's high-res path is /4, so after 4x decoder (16x) we're at /2
		# ResNet goes to /2 initially, so after 4x decoder (16x) we're at /32 then to /2
		# Using PixelShuffle for fast learnable upsampling (conv runs at /2, shuffle is just reshape)
		if 'hrnet' in arch:
			self.final_upsample = nn.Sequential(
				nn.Conv2d(decoder_dim[-1], decoder_dim[-1] * 4, kernel_size=3, padding=1),
				nn.PixelShuffle(2),  # 128 channels at /2 → 32 channels at /1
				nn.ReLU(inplace=True),
			)
		else:
			self.final_upsample = nn.Identity()
		
		# Prediction head: decoder features (32) + coordy (1) + RGB skip (3) = 36 channels
		# Two 3×3 convs for 5×5 effective receptive field with gradient checkpointing
		self.pixel_block1 = nn.Sequential(
			nn.Conv2d(decoder_dim[-1] + 1 + 3, 32, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
		)
		self.pixel_block2 = nn.Sequential(
			nn.Conv2d(32, 32, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
		)
		self.pixel_out = nn.Conv2d(32, 4, kernel_size=1)  # Final prediction

		# Replace BatchNorm with GroupNorm if requested (for stable training at small batch sizes)
		if norm_type == 'group':
			replace_bn_with_gn(self, gn_groups)

	# self.dc_pluse = nn.Conv2d(decoder_dim[-1], NUM_MARKER + 1, kernel_size=1)  #softmax

	def forward(self, batch, L=None):
		device = self.D.device
		# if 'loss' in self.output_type:
		# 	L = batch['series'].shape[-1]

		image = batch['image'].to(device)
		B, _3_, H, W = image.shape
		x = image.float() / 255
		x = (x - self.mean) / self.std
		
		# Save normalized input for RGB skip connection (full resolution spatial info)
		x_input = x

		coordy = torch.arange(H, device=device).reshape(1, 1, H, 1).repeat(B, 1, 1, W)
		coordx = torch.arange(W, device=device).reshape(1, 1, 1, W).repeat(B, 1, H, 1)
		coordy = coordy/(H-1)*2-1
		coordx = coordx/(W-1)*2-1

		# unet ------------------------------------
		e = self.encoder
		if 'resnet' in e.default_cfg['architecture']:
			encode = encode_with_resnet(
				e, x, 
				use_checkpointing=self._encoder_checkpointing,
				checkpoint_ratio=self._encoder_ratio
			)
		elif 'hrnet' in e.default_cfg['architecture']:
			encode = encode_with_hrnet(
				e, x,
				use_checkpointing=self._encoder_checkpointing,
				checkpoint_ratio=self._encoder_ratio
			)
		else:
			encode = encode_with_convnext(
				e, x, 
				use_checkpointing=self._encoder_checkpointing,
				checkpoint_ratio=self._encoder_ratio
			)
			
		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1] + [None]
		)
		
		# Final upsample for HRNet to reach full resolution
		last = self.final_upsample(last)

		# head: concat decoder features + y-coord + raw RGB for precise spatial info
		B,_,h,w = last.shape
		last = torch.cat([last, coordy, x_input], dim=1)

		# Apply prediction head with gradient checkpointing for memory efficiency
		# Always checkpoint the head during training (operates at full resolution)
		if self.training:
			last = checkpoint.checkpoint(self.pixel_block1, last, use_reentrant=False)
			last = checkpoint.checkpoint(self.pixel_block2, last, use_reentrant=False)
		else:
			last = self.pixel_block1(last)
			last = self.pixel_block2(last)
		pixel_logit = self.pixel_out(last)
		# p = (6.0 * pixel).softmax(dim=2)
		# p = p.clamp_min(1e-12).pow(2.0);
		# prob = p / (p.sum(dim=2, keepdim=True) + 1e-12)
		#p = batch['pixel'].to(device)  +0*p



		#series = prob_to_series(prob, L)
		output = {}
		# Only compute pixel-supervised loss if labels are provided.
		if ('loss' in self.output_type) and ('pixel' in batch):
			# output['pixel_loss'] = regularize_loss(
			# 	prob,
			# 	truth=batch['pixel'].to(device),
			# )
			# output['pixel_loss']=F.cross_entropy(
			# 	pixel.squeeze(1),
			# 	batch['pixel'].to(device).max(2)[1].squeeze(1),
			# )
			output['pixel_loss'] = F.binary_cross_entropy_with_logits(
				pixel_logit,
				batch['pixel'].to(device),
				pos_weight=torch.tensor([10]).to(device),
			)
			#---
			# output['mse_loss'] = F.mse_loss(
			# 	series, batch['series'].to(device)
			# )
			# output['snr_loss'] = F_snr(
			# 	series, batch['series'].to(device)
			# )

		if 'infer' in self.output_type:
			output['pixel_logit'] = pixel_logit
			output['pixel'  ] = torch.sigmoid(pixel_logit)
		else:
			# Expose logits for external trainers even if output_type is customized.
			output['pixel_logit'] = pixel_logit


		return output

def run_check_net():
	H, W = 320, 320
	batch_size = 4


	batch = { #dummy data
		'image':  torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'pixel':  torch.from_numpy(np.random.choice(13 + 1, (batch_size, 4, H, W))).float(),
	}


	net = Net(pretrained=True, use_checkpointing=True).cuda()
	# print(net)

	with torch.no_grad():
		with torch.amp.autocast('cuda'):
			output = net(batch)
	# ---

	print('batch')
	for k, v in batch.items():
		if k in ['sampling_length','pixel_to_mv']:
			print(f'{k:>32} : {v} ')
		else:
			print(f'{k:>32} : {v.shape} ')

	print('output')
	for k, v in output.items():
		if 'loss' not in k:
			print(f'{k:>32} : {v.shape} ')
	print('loss')
	for k, v in output.items():
		if 'loss' in k:
			print(f'{k:>32} : {v.item()} ')

# main #################################################################
if __name__ == '__main__':
	run_check_net()
