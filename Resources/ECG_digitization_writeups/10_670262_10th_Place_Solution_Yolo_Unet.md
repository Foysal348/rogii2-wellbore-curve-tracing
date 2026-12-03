# 10th Place Solution - Yolo+Unet

id 670262 | votes 16 | PhysioNet - Digitization of ECG Images

Thank you to Kaggle and the sponsors for this amazing and fun competition. It was a great learning experience. I dedicated some time at the beginning and end of the competition, but unfortunately I had to stop developing models 10 days before the end to go on vacation, so I will be brief.

My solution is composed by two approaches using a slightly different 3 stage pipeline each.
Both approaches uses a keypoints detection with a linear transformation, a grid rectification and a signal extraction stage. 

The main difference between the approaches is that one rectify the images based in the intersection points of the horizontal and vertical lines, plus delaunay triangularization to translate the points to the original positions. The second rectification approach uses a segmentation Unet multilabel model trained to enumerate all vertical and horizontal grid lines and given the lines segment masks finds the position of each line pixel to be translated to the original position. 

1. Keypoint detection and image transformation:
This stage detect 22 important keypoints in the image using yolo v12. Using the detected position of the keypoints is possible to estimate the Homography matrix to move, rotate and scale the keypoints to best match the ideal position of each keypoint. The ideal position is given by the position each keypoint is placed in images of type 0001 (original). So basically this stage automatically rotate the image and place the keypoints in the closest position as possible without distorting the image. As this is a linear transformation it will preserve all distortions in the image. This stage is done mostly to rotate the image and place all keypoints approximately in the correct position.
To train the yolo keypoint detector, basically, I used all 977 images of type 0001 and applied several augmentations to simulate all image types, scales and rotations as possible. This surprisingly worked very well to detect keypoints from all image types. Also the homography + warpPerspective transformation still works very well even if some keypoints weren't detected.

2. Grid Rectification:
The goal of this stage is to remove all the spatial distortions from the image. To achieve this I trained a unet multilabel segmentation model to detect the masks of all the 54 vertical and 42 horizontal lines in the image. Each line was indexed with a label, so the Unet predicts the line number and the corresponding segmentation mask of each line, this makes possible to map each pixel to the original, non-distorted position. 
In the beggining of the challenge I used a simple 2 channel Unet segmentation model to segment all vertical lines in a channel and all horizontal in the other channel. Given the prediction mask I calculated all intersection points of horizontal and vertical grid lines and enumerate according to the spatial position. This provided a grid map that I used to create triangles using delaunay algorithm, then just moved each 3 points to the correct position of type 0001 images.
Close to the end of the challenge I invested some time to create an even better rectification algorithm and came with the grid lines multilabel approach, this improved my results in public LB from 18dB range to 21dB range 

3. Signal Extraction:
Each ECG image contains 16 small segments, what I did is split each full image in 16 smaller images, each with a shape of 640x984 and named each image with the corresponding segment name: I, II, III, avR, avL, V1, etc. So each image gives 16 new smaller segment images that I feed to an Unet model that predicts the ECG signal mask, then a vertical argmax is applied to extract the position of the most probable vertical pixel for each x position. Using smaller images is better to manage training batch size and avoid using extremely large images.


ps. since I'm still on vacation, I will update this text periodically.