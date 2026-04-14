# Lab 8: Vision Lab

## The x, y distance of the unknown cones?

**Unknown Cone (cone_unknown.png):**
- x_car (forward distance): **60.32 cm**
- y_car (lateral distance): **-12.91 cm** (negative = right of center)

**Calibration Parameters Used:**
- Camera intrinsic matrix fx=694.72, fy=695.55, cx=449.37, cy=258.65
- Camera mounting height H = 13.82 cm (calculated from cone_x40cm.png)
- Checkerboard: 6x8 internal corners, 25cm square size
- Calibration RMS error: 0.6439

## Lane Detection Result Image

## Integrated Object Detection + Distance Calculation Result Image
(FILL ME IN)

## Nerual Network Training & Testing Loss Plot
(FILL ME IN)

## Is FP16 faster? Why?
FP16 inference time (ms): (FILL ME IN)

FP32 inference time (ms): (FILL ME IN)

You should time only the inference part and average out at least 100 inference cycles.
