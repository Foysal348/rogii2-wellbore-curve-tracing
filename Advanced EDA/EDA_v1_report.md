# ROGII-2 Advanced EDA v1 report

```

## 1. Inventory and image sizes  (t=1s)
train wells: 5913 {'b01': 500, 'b02': 500, 'b03': 500, 'b04': 500, 'b05': 500, 'b06': 500, 'b07': 500, 'b08': 499, 'b09': 500, 'b10': 499, 'b11': 500, 'b12': 415}
modes: {('test', 'RGB'): 569, ('test', '1'): 192, ('test', 'P'): 184, ('test', 'RGBA'): 51, ('test', 'L'): 4, ('train', 'RGB'): 4781, ('train', 'RGBA'): 537, ('train', '1'): 316, ('train', 'P'): 268, ('train', 'L'): 11}
            W                                                             H                                                              
        count    mean    std    min     25%     50%     75%     max   count     mean      std    min      25%      50%      75%       max
split                                                                                                                                    
test   1000.0  1494.0  449.0  385.0  1010.0  1700.0  1701.0  5100.0  1000.0  62024.0  45981.0  641.0  26341.0  47854.0  92442.0  207957.0
train  5913.0  1535.0  419.0  287.0  1275.0  1700.0  1700.0  7030.0  5913.0  66498.0  49492.0  717.0  25001.0  52256.0  98705.0  282834.0
                     W              H        
                median   max   median     max
part                                         
b01             1700.0  4800  50361.0  211925
b02             1700.0  3000  59880.5  223482
b03             1700.0  2933  50732.0  242504
b04             1700.0  6800  57670.5  227848
b05             1700.0  5398  55867.0  282834
b06             1700.0  4964  46837.0  240068
b07             1700.0  2835  55180.0  222828
b08             1700.0  4323  53203.0  226352
b09             1700.0  7030  50663.5  202396
b10             1700.0  4293  50260.0  227652
b11             1700.0  7030  52485.5  214831
b12             1700.0  3647  45386.0  224690
test_images_01  1700.0  5100  51241.5  206618
test_images_02  1695.0  2970  41921.0  207957
total pixels (Gpx): train 634.9  test 98.1

## 2. Annotation statistics  (t=675s)
      n_curves  n_gaps  n_zone  zone_cover        H
part                                               
b01        4.0     7.0     3.0         1.0  50361.0
b02        5.0    12.0     3.0         1.0  59880.5
b03        4.0     9.5     2.0         1.0  50732.0
b04        4.0    10.0     3.0         1.0  57670.5
b05        4.0     8.0     3.0         1.0  55867.0
b06        4.0     7.0     2.0         1.0  46837.0
b07        4.0    10.0     2.5         1.0  55180.0
b08        5.0    13.0     3.0         1.0  53203.0
b09        4.0     8.0     3.0         1.0  50663.5
b10        4.0     8.0     3.0         1.0  50260.0
b11        4.0    10.0     2.5         1.0  52485.5
b12        4.0     5.0     3.0         1.0  45386.0
curves/well: {'count': 5913.0, 'mean': 7.6, 'std': 7.8, 'min': 1.0, '25%': 2.0, '50%': 4.0, '75%': 11.0, 'max': 95.0}
wells with 0 curves: 0 | with >300 curves: 0
zone rects/well: {1: 1168, 2: 1700, 3: 787, 4: 613, 5: 259, 6: 1160, 7: 33, 8: 89, 9: 29, 10: 33, 11: 8, 12: 16, 13: 3, 14: 1, 15: 5}
zone height / image height: {'count': 5913.0, 'mean': 0.938, 'std': 0.163, 'min': 0.01, '25%': 0.998, '50%': 1.0, '75%': 1.0, 'max': 1.677}
curve y-extent: {'count': 44775.0, 'mean': 39568.0, 'std': 43374.0, 'min': 1.0, '5%': 1608.0, '25%': 3118.0, '50%': 20166.0, '75%': 81702.0, '95%': 110971.0, 'max': 282714.0}
curve x-width (x1-x0): {'count': 44775.0, 'mean': 266.0, 'std': 564.0, 'min': 0.0, '5%': 30.0, '50%': 211.0, '95%': 669.0, 'max': 70487.0}
curves with gaps: 0.463; gaps/curve mean 11.87; gap length median 62 p95 5382
backtracking (length fraction going up): share of curves with >1%: 0.0000, >10%: 0.0000
wrap-like jumps (|dx|>40 within 3 rows): share of curves with >=1: 0.449, mean per curve 71.35
annotated points outside zone (curve-level mean in_zone_frac): 0.9987
GT curves longer than 2,000,000 px (above the submission limit): 9; longest 7804719 px
curve length / y-extent (wiggliness): median 1.3 p95 6.4
vertices per 1000 px of curve: median 109.1

## 3. Metric windows  (t=1130s)
windows/well (scored): {'count': 5913.0, 'mean': 38.6, 'std': 29.2, 'min': 1.0, '25%': 15.0, '50%': 29.0, '75%': 60.0, 'max': 177.0}
annotated curves per scored window: {'count': 228018.0, 'mean': 5.0, 'std': 3.9, 'min': 1.0, '10%': 1.0, '50%': 3.0, '90%': 11.0, '99%': 12.0, 'max': 31.0}
{'b01': 4.0, 'b02': 3.0, 'b03': 3.0, 'b04': 3.0, 'b05': 3.0, 'b06': 3.0, 'b07': 3.0, 'b08': 4.0, 'b09': 3.0, 'b10': 3.0, 'b11': 3.0, 'b12': 3.0}
share of windows with exactly 1 curve: 0.177

## 4. Crossings  (t=1130s)
crossings per well: {'count': 260.0, 'mean': 6321.2, 'std': 14555.4, 'min': 0.0, '50%': 287.5, '90%': 22926.0, 'max': 116991.0}
share of wells with >=1 crossing: 0.688
rows where two curves are within 4 px, per well: median 2897, p90 878479
      crossings  touch_rows
part                       
b01       399.5      6559.0
b02        16.0       224.0
b03       528.0      2326.0
b04       202.5      2725.0
b05       413.0      5393.0
b06       157.5       681.0
b07       472.0      1142.0
b08       685.0      3660.0
b09       455.5      8720.0
b10       221.0      2651.0
b11      3699.0     20760.0
b12        41.0        70.0

## 5. Colour and dash style  (t=1143s)
wells sampled: 72 curves: 522
curve hue share: {'black': 0.483, 'red': 0.182, 'green': 0.167, 'blue': 0.138, 'orange/brown': 0.019, 'yellow': 0.006, 'purple/magenta': 0.004, 'grey': 0.002}
hue share per batch:
hue   black  blue  green  grey  orange/brown  purple/magenta   red  yellow
part                                                                      
b01    0.29  0.18   0.35  0.00          0.00            0.00  0.18    0.00
b02    0.44  0.00   0.33  0.00          0.00            0.00  0.22    0.00
b03    0.34  0.23   0.20  0.00          0.02            0.00  0.20    0.00
b04    0.50  0.19   0.11  0.00          0.00            0.00  0.20    0.00
b05    0.45  0.14   0.12  0.02          0.00            0.00  0.26    0.02
b06    0.26  0.16   0.35  0.00          0.03            0.06  0.13    0.00
b07    0.30  0.20   0.50  0.00          0.00            0.00  0.00    0.00
b08    0.62  0.05   0.14  0.00          0.04            0.00  0.15    0.00
b09    0.57  0.04   0.16  0.00          0.06            0.00  0.14    0.04
b10    0.58  0.12   0.14  0.00          0.00            0.00  0.16    0.00
b11    0.56  0.12   0.06  0.00          0.03            0.00  0.22    0.00
b12    0.34  0.32   0.16  0.00          0.00            0.00  0.18    0.00
distinct hues per well: median 2
ink_frac (low = dashed/dotted/faint): {'count': 522.0, 'mean': 0.97, 'std': 0.09, 'min': 0.27, '10%': 0.93, '25%': 0.97, '50%': 1.0, 'max': 1.0}
share of curves with ink_frac < 0.7 (likely dashed/dotted): 0.025
share of curves sharing a hue with another curve of the same well: 0.334

## 6. Masks  (t=1534s)
          id part           shape  mask_px  px_per_curve_px  mask_outside_zone  pos_frac
0   01751196  b01    (30210, 868)   506815         2.148735       4.371141e-01  0.019328
1   01f6d380  b01    (13669, 677)   384246         2.027962       5.556466e-01  0.041523
2   18c9101e  b02   (74004, 2142)  1108137         2.287592       4.847144e-01  0.006991
3   1988e8c9  b02   (15493, 1125)   244513         2.328978       5.706445e-01  0.014029
4   2e5c8078  b03   (86065, 1700)  1865681         1.635696       5.359973e-07  0.012752
5   2efd4fa2  b03     (8510, 818)    39811         2.650228       0.000000e+00  0.005719
6   455348f7  b04  (112901, 1700)  1366651         2.515119       1.555093e-01  0.007121
7   45e64048  b04   (22903, 1700)   624362         1.757333       0.000000e+00  0.016036
8   5ba2e391  b05   (34133, 1701)  1012228         1.660199       1.000000e+00  0.017434
9   5c0d52b3  b05  (204623, 1700)  5810202         1.902443       0.000000e+00  0.016703
10  729eb149  b06   (65106, 1700)   615090         2.763505       0.000000e+00  0.005557
11  7351493f  b06   (23835, 1125)   686934         2.036983       7.522222e-01  0.025618
12  8880da77  b07   (57367, 1700)   617444         2.662379       0.000000e+00  0.006331
13  895f7567  b07   (14898, 1125)   154845         2.204649       1.000000e+00  0.009239
14  9e53811c  b08   (31465, 1650)   572867         2.062597       0.000000e+00  0.011034
15  9ec9d9f2  b08   (89102, 1888)  1058861         2.318087       1.959370e-02  0.006294
16  b2f3fecc  b09   (99200, 2154)  3656570         1.999512       5.733414e-01  0.017113
17  b35a5a8c  b09   (41302, 1700)   899929         1.751477       0.000000e+00  0.012817
18  c86674fb  b10  (171456, 1700)   728781         2.540696       1.372154e-06  0.002500
19  c9034234  b10  (225763, 2550)  2115876         2.662745       0.000000e+00  0.003675
20  dccc26d1  b11  (128187, 1650)  3041674         2.791496       1.725606e-01  0.014381
21  dd7692bf  b11  (124231, 1700)  1522208         2.344011       6.569404e-07  0.007208
22  f0eadf41  b12   (91380, 1275)  1943113         2.351570       5.146381e-07  0.016678
23  f17006da  b12   (91376, 1700)  2704407         2.072645       0.000000e+00  0.017410
mask line width ~ px_per_curve_px median 2.25; positive pixel fraction median 0.01278

## 7. Metric sensitivity (b12)  (t=1573s)
ground truth                                            0.9999
all curves shifted by 1 px in x                         0.9999
all curves shifted by 2 px in x                         0.9999
all curves shifted by 3 px in x                         0.9999
all curves shifted by 4 px in x                         0.9644
all curves shifted by 5 px in x                         0.5830
all curves shifted by 6 px in x                         0.5009
all curves shifted by 8 px in x                         0.4122
gaussian x jitter sd=1 px (resampled 3 px)              0.9997
gaussian x jitter sd=2 px (resampled 3 px)              0.9951
gaussian x jitter sd=3 px (resampled 3 px)              0.9720
fragmented: every curve cut every 200 rows              0.0214
fragmented: every curve cut every 400 rows              0.0762
fragmented: every curve cut every 800 rows              0.4476
fragmented: every curve cut every 1600 rows             0.9235
fragmented: every curve cut every 3200 rows             0.9907
fragmented every 800 rows, offset 400 (cuts inside windows) 0.3233
merged: neighbouring curves joined in pairs (null between) 0.7606
merged: all curves of a well = one curve                0.4256
missed: 10% of curves dropped                           0.9341
duplicates: 10% curves duplicated (+2 px)               0.9691
missed: 25% of curves dropped                           0.8109
duplicates: 25% curves duplicated (+2 px)               0.9068
missed: 50% of curves dropped                           0.6062
duplicates: 50% curves duplicated (+2 px)               0.8194
spurious: +1 random vertical 1600-row lines in zone     0.9837
spurious: +5 random vertical 1600-row lines in zone     0.9273
spurious: +20 random vertical 1600-row lines in zone    0.7981
gaps bridged with straight lines (nulls removed)        0.9811

## 8. Figures  (t=3374s)

## done  (t=3476s)
```
