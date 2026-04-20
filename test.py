from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Use one-to-one head (default, no NMS required)
results = model.predict("0.png")  # inference
metrics = model.val(data="coco8.yaml") 
print(metrics)  # validation
model.export(format="onnx")  # export