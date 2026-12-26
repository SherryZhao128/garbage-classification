"""FP32 encoder-only latency on a single 224 pixel square image."""
import statistics, time
from garbage_cv.compare import encoder,DEVICE,MODEL_NAMES,torch,OUT
from garbage_cv.common import write_json
if __name__=='__main__':
    torch.set_num_threads(4)
    data=torch.zeros(1,3,224,224,device=DEVICE)
    report={}
    with torch.inference_mode():
        for name in MODEL_NAMES:
            net=encoder(name)
            elapsed=[]
            for i in range(120):
                if DEVICE=='cuda': torch.cuda.synchronize()
                t=time.perf_counter()
                net(data)
                if DEVICE=='cuda': torch.cuda.synchronize()
                if i>=20: elapsed.append((time.perf_counter()-t)*1000)
            report[name]=statistics.median(elapsed)
            print(name,report[name])
            del net
    write_json(OUT/'latency_ms.json',report)
