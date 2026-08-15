from ultralytics import YOLO

if __name__ =='__main__':
    model=YOLO('yolo11n_Sim.yaml')

    model.train(data='data.yaml',
                 epochs=100, 
                 imgsz=640,
                name='yolo11n_Sim',
                device='cuda:0',
                batch=0.6,
                patience=50,
                save=True,
                save_period=20,
                workers=4,
                )
    model1=YOLO('yolo11n.yaml')
    model1.train(data='data.yaml',
                 epochs=100, 
                 imgsz=640,
                name='yolo11n_experiment',
                device='cuda:0',
                batch=0.6,
                patience=50,
                save=True,
                save_period=20,
                workers=4,
                )
