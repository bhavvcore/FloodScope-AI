Place model weights in this folder.

  flood_yolov8_seg.pt   Optional. A YOLOv8-seg model fine-tuned on flood
                        imagery. When present, it replaces the OpenCV
                        segmentation path.

  yolov8n.pt            Optional. Stock YOLOv8-nano detector used for
                        exposed-asset counting. Downloads automatically on
                        first run if ultralytics has internet access.

The application runs correctly with this folder empty.
