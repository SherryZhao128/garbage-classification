"""Recreate the within-dataset confusion matrices from independent test predictions."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

out=Path('results')
cmap=LinearSegmentedColormap.from_list('ink',['#f1f6f8','#8cbcc3','#11566a'])
for name in ['trashnet','realwaste']:
    if not (out/f'{name}.json').exists(): continue
    d=json.loads((out/f'{name}.json').read_text())
    names=['纸板','玻璃','金属','纸张','塑料','其他'] if name=='trashnet' else ['纸板','厨余','玻璃','金属','其他','纸张','塑料','纺织','植被']
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),layout='constrained')
    for ax,tag,title in zip(axes,[d['winner'],'both'],['基线','水平翻转与类别加权']):
        cm=np.array(d['variants'][tag]['test']['confusion_matrix'])
        rate=cm/cm.sum(1)[:,None]
        ax.imshow(rate,vmin=0,vmax=1,cmap=cmap)
        idx=np.arange(len(names))
        ax.set_xticks(idx,names,rotation=40,ha='right',fontsize=11)
        ax.set_yticks(idx,names,fontsize=11)
        ax.set_title(title,fontsize=14,pad=9)
        ax.tick_params(length=0,pad=5)
        for side in ax.spines.values(): side.set_visible(False)
        for (i,j),k in np.ndenumerate(cm):
            if k: ax.text(j,i,str(k),ha='center',va='center',fontsize=11,
                          color='white' if rate[i,j]>.64 else '#102634')
    fig.savefig(out/f'{name}_matrix.png',dpi=220,bbox_inches='tight')
    plt.close(fig)
