"""Make a locally bundled scikit-learn benchmark CSV; 0 is malignant, 1 benign."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer
p=Path('benchmarks/cesr_breast_demo.csv')
data=load_breast_cancer()
df=pd.DataFrame(data.data,columns=['f'+str(i) for i in range(data.data.shape[1])])
df['diagnosis']=data.target
df.to_csv(p,index=False)
print('Created',p,'(0 = malignant, 1 = benign). Research demonstration only.')
