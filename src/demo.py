from pathlib import Path
import cv2
import numpy as np

def create_demo(folder):
    folder.mkdir(parents=True,exist_ok=True); path=folder/'synthetic_input.avi'; w,h=640,360
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),15,(w,h)); labels=[]
    if not writer.isOpened(): raise RuntimeError('Demo writer unavailable')
    try:
        for i in range(45):
            img=np.full((h,w,3),65,np.uint8); x=40+i*8; y=200
            cv2.rectangle(img,(x,y),(x+150,y+75),(150,130,90),-1)
            cv2.rectangle(img,(x+40,y+42),(x+110,y+62),(240,240,240),-1)
            cv2.putText(img,'DEMO',(x+43,y+57),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
            labels.append([((x+40)/w,(y+42)/h,(x+111)/w,(y+63)/h)]); writer.write(img)
    finally: writer.release()
    return path,labels
