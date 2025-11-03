import cv2
import numpy as np
import argparse
import time
from utils import draw_box, box_center, is_helmet_on_person

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='', help='Path to detection model (ONNX/Caffe/TensorFlow supported by OpenCV DNN)')
    p.add_argument('--config', default='', help='Optional config (prototxt etc.)')
    p.add_argument('--labels', default='models/labels.txt', help='Labels file path (one label per line)')
    p.add_argument('--webcam', type=int, default=0, help='Webcam device id (default 0)')
    p.add_argument('--conf', type=float, default=0.4, help='Confidence threshold for model detections')
    p.add_argument('--fallback', action="store_true", help='Run fallback demo mode (no model required)')
    return p.parse_args()

def load_labels(path):
    try:
        with open(path, 'r') as f:
            return [l.strip() for l in f if l.strip()]
    except Exception:
        return []

def load_dnn(model_path, config_path=''):
    net = cv2.dnn.readNet(model_path, config_path) if config_path else cv2.dnn.readNet(model_path)
    return net

def ssd_postprocess(outs, frame_shape, conf_threshold=0.4, labels=None):
    h,w = frame_shape[:2]
    dets = []
    # Expecting SSD output shape (1,1,N,7)
    if hasattr(outs, 'shape') and len(outs.shape) == 4 and outs.shape[3] == 7:
        for i in range(outs.shape[2]):
            det = outs[0,0,i]
            score = float(det[2])
            if score < conf_threshold:
                continue
            class_id = int(det[1])
            x1 = int(det[3]*w)
            y1 = int(det[4]*h)
            x2 = int(det[5]*w)
            y2 = int(det[6]*h)
            label = labels[class_id] if labels and class_id < len(labels) else str(class_id)
            dets.append({'box':(x1,y1,x2,y2),'label':label,'conf':score})
    return dets

def fallback_detect(frame, bg_subtractor):
    # Use background subtractor to find moving regions (person proxies)
    fg = bg_subtractor.apply(frame)
    # Morphology to clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.dilate(fg, kernel, iterations=2)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    persons = []
    helmets = []
    h,w = frame.shape[:2]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1500:  # ignore small
            continue
        x,y,ww,hh = cv2.boundingRect(cnt)
        x2,y2 = x+ww, y+hh
        # limit to reasonable human aspect ratios
        ar = hh/(ww+1e-6)
        if ar < 0.6:  # too wide to be person
            continue
        persons.append({'box':(x,y,x2,y2),'label':'person','conf':0.9})
        # heuristic helmet detection: check for yellow-ish pixels in upper region
        head_region = frame[y:y+int(hh*0.25), x:x+ww]
        if head_region.size == 0:
            continue
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        # yellow range (typical hardhat color)
        lower = np.array([15, 80, 80])
        upper = np.array([40, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        if cv2.countNonZero(mask) > 0.01 * head_region.shape[0] * head_region.shape[1]:
            # create helmet box roughly above head center
            hx1 = x + int(ww*0.2)
            hx2 = x + int(ww*0.8)
            hy1 = y
            hy2 = y + int(hh*0.2)
            helmets.append({'box':(hx1,hy1,hx2,hy2),'label':'helmet','conf':0.8})
    return persons, helmets

def main():
    args = parse_args()
    labels = load_labels(args.labels)
    use_model = bool(args.model) and not args.fallback
    net = None
    if use_model:
        print('Loading model:', args.model)
        net = load_dnn(args.model, args.config)
    else:
        print('Running in fallback demo mode (no model). Use --model to enable DNN mode.')
    cap = cv2.VideoCapture(args.webcam)
    if not cap.isOpened():
        print('Cannot open webcam', args.webcam)
        return
    bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    fps_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h,w = frame.shape[:2]
        detections = []
        helmets = []
        if use_model and net is not None:
            inp_w, inp_h = 300,300
            blob = cv2.dnn.blobFromImage(frame, scalefactor=1.0/127.5, size=(inp_w, inp_h), mean=(127.5,127.5,127.5), swapRB=True, crop=False)
            net.setInput(blob)
            outs = net.forward()
            detections = ssd_postprocess(outs, frame.shape, conf_threshold=args.conf, labels=labels)
            helmets = [d for d in detections if d['label'].lower()=='helmet']
            persons = [d for d in detections if d['label'].lower()=='person']
        else:
            persons, helmets = fallback_detect(frame, bg_sub)
            detections = persons + helmets
        # draw detections and check compliance
        for d in detections:
            color = (0,255,0) if d['label'].lower()=='person' else (255,165,0)
            draw_box(frame, d['box'], d['label'], conf=d.get('conf', None), color=color)
        # compliance check per person
        persons_only = [d for d in detections if d['label'].lower()=='person']
        helmets_only = [d for d in detections if d['label'].lower()=='helmet']
        for i,p in enumerate(persons_only):
            has_helmet = any(is_helmet_on_person(p['box'], h['box']) for h in helmets_only)
            status = 'Helmet: YES' if has_helmet else 'Helmet: NO'
            x1,y1,_,_ = p['box']
            cv2.putText(frame, status, (x1, max(y1-8,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0) if has_helmet else (0,0,255), 2)
            if not has_helmet:
                cx,cy = box_center(p['box'])
                cv2.putText(frame, 'HELMET VIOLATION', (cx-80, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        # FPS
        fps = 1.0 / (time.time() - fps_time + 1e-6)
        fps_time = time.time()
        cv2.putText(frame, f'FPS: {int(fps)}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        cv2.imshow('Compliance Monitor (press q or ESC to quit)', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
