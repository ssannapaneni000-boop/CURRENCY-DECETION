# Indian paper currency detection using ```opencv3``` and ```python3```

## Run

```powershell
python detect.py files/test_20_2.jpg
```

Additional options:

```powershell
python detect.py files/test_100_2.jpg --show
python detect.py files/test_50_1.jpg --json
python detect.py files/test_500_1.jpg --ratio 0.789 --min-matches 8
```

The script exits with status `0` when a denomination is detected and `1` when no match is found.

The failed parts are in try.py

UE14CS348 course - mini project  
Digital Image Processing  


## TODO:
### 	Figure out four point transform
###	Figure out testing data warping
### 	Use webcam as input
### 	Figure out how to use contours
### 		Currently detects inner rect -> detect outermost rectangle
### 	Try using video stream from android phone