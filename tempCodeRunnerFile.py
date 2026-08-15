# import os
# import glob

# dataset_root = r"D:\Users\AD\vscode\code\homework\fa031\NEU-DET"

# def generate_absolute_path(split_name):
#     """
#     split_name: 'train' 或 'valid'
#     """

#     img_dir = os.path.join(dataset_root, split_name, "images")
    

#     img_files = glob.glob(os.path.join(img_dir, "*.jpg"))
    
#     if not img_files:
#         print(f" 在 {img_dir} 没找到图片")
#         return

#    
#     img_files = [p.replace("\\", "/") for p in img_files]
#     output_txt = os.path.join(dataset_root, f"{split_name}.txt")
    
#     with open(output_txt, 'w', encoding='utf-8') as f:
#         f.write('\n'.join(img_files))
        
#     print(f"✅ 已生成绝对路径文件: {output_txt}")
#     print(f"   示例: {img_files[0]}")

# if __name__ == "__main__":
#     generate_absolute_path("train")  
#     generate_absolute_path("valid")  

#==============================================================

from ultralytics import YOLO

# 1. 随便加载一个模型
model = YOLO("runs\\detect\\yolo11n_Sim\weights\\best.pt") 

print(model.info(detailed=True))  # 打印模型信息