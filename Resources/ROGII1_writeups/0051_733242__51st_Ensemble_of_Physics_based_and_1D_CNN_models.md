# [51st] Ensemble of Physics-based and 1D-CNN models

Authors: nathanael rk | votes 4 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733242

First of all, I also would like to thank the organizers for such an interesting but at the same time fierce competition. I also would like to congrats the winners and the top teams especially those who had acheived consistent result on the public and private LB. I also want to express my empathy to those who were less lucky.

### Summary

Every model  is solely based on gamma ray comparison between candidates dip and `tvt_start` , for each slice of horizontal gamma ray data , and use beam search with constraints to find the best 'path'. 

In general, each model slices the horizontal gr data into equal length slices,  compares gamma rays, and computes TVT and averages predictions over all defined `slice_len` (400, 500 , 600 , 700)

- 'physics-based' models are using a combination of `weighted_rmse` that assign higher weight on data point around peaks and valleys with specific prominence and width detected using `scipy.signal.find_peaks` , Pearson coefficient , rmse of derivative of gamma ray , and a very simplified 'dtw-like' rmse that use a min pooling over a small window for each data point [best public LB 7.1ft private 9.0ft].

- 1d-cnn are lightweight and mostly using dilated convolution kernel. Some models are using residuals connections, dephtwise separable convolution, some are using maxpooling as final pooling,  some other are using spatial pyramid pooling. Training usually takes less than 5 min, but needed to run multiple experiments to find the best as rmse metric varies a lot [best public LB 6.2ft private 8.2ft for a single model] 

To score candidates, each model uses typewell gr data  and a mixed version of typewell + lateral well (before PS) data and takes the min score

Beam search constraint includes a `max_dip_variation` of  2.0° between two consecutive slices , `neighbor_dip_constraint` of 1.5° if a nearby parrallel well is available, and `tvt_offset` of 2 and 5 ft, and only use rmse of gr if the standard deviation of horizontal gr is below 0.19 (for normalized gr)  to deal with potential constant tvt slice

Final ensemble is composed of  2 'physics_based' or 'heuristic' models , 6 x 3 1D-CNN models and 1 x 4 1D-CNN   
6x3: 6 different architectures and 3 different `slice_len` (500 , 600 , 700)

Final submission is an 'average of average' per `slice_len` per model,  and runs about 8h on GPU because of large number of candidates to score. 


Best private LB submission was the one who didn't use neighbor constraint...

### Training setup for CNN:
For each slice_len:
- generate candidate  synth gr around the true dip and use a linear dip distance as target 
- lr 1e-3
- AdamW optimizer with weight decay 1e-2
- MSELoss
- epochs 40
- models where val loss was too far from train loss were rejected 
- best models were selected based on mean per well rmse of TVT on validation

### Most useful/impactful formulas (Gemini's):

 -  `path_tvts = tvt_starts + md_steps * test_dip_vals - dz_path`

 -  `synthetic_gr = self.interp_1d_vectorized(path_tvts, tw_tvts, tw_gr_vals)`
 
### What didn't work (for me):
- Almost every ML approaches... the main focus was therefore directed on 'physics-based' model, then cnn models later
- Using torch `grid_sample` for gr interpolation
- Dynamic slicing based on linearity of Z and structure of GR 
- Using an allowed tvt_offset higher than 5.0 ft for beam search to 'catch' Fault (while it somewhat worked , it increased the overall rmse)

### Final thoughts
This , I must say, was one of the toughest competition I've ever been in at this point, almost gave up...  Designing the physical based model was a rewarding and critical step. It also reminds me that we, pretrained human , just need a few meaningful samples to understand a concept ...

Thanks to ROGII, Kaggle, and the Kaggle Community