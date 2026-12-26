"""Predict a local picture with an experiment's trained head."""
import argparse
from PIL import Image, ImageOps
import joblib
from garbage_cv.compare import CACHE, DEVICE, OUT, encoder, make_transform, torch
from garbage_cv.common import read_json

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['realwaste','trashnet'])
    p.add_argument('image')
    p.add_argument('--variant',default='both')
    args=p.parse_args()
    d=read_json(OUT/f'{args.dataset}.json')
    variant=d['variants'][args.variant]
    net=encoder(variant['model'])
    clf=joblib.load(CACHE/f'{args.dataset}_{args.variant}.joblib')
    with Image.open(args.image) as im:
        x=make_transform()(ImageOps.exif_transpose(im).convert('RGB'))
    with torch.inference_mode():
        prob=clf.predict_proba(net(x[None].to(DEVICE)).cpu().numpy())[0]
    for i in prob.argsort()[::-1][:3]:
        print(d['classes'][i],f'{prob[i]:.2%}')
