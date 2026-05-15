"""
基于用户年收入 和消费指数 根据用户的相似性进行聚类

"""
import os
os.environ['OMP_NUM_THREADS'] = '1'   #设置os程序不让报错

import matplotlib
matplotlib.use('TkAgg')
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score, silhouette_score
import pandas as pd

#1.定义函数 找 聚类的质心数
def dm01_find_k():
    #1.加载数据
    df=pd.read_csv('data/customers.csv')
    # df.info()
    #2.定义不同k值评估效果
    sse_list=[]         #只考虑 簇内，越小越好
    sc_list=[]          #考虑簇内和簇间，越大越好

    x=df.iloc[:,3:5]


    #3.定义for循环，测试不同k值的效果
    for k in range(2,20):
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=0)
        estimator.fit(x)
        y_pred = estimator.predict(x)
        #分别把评分添加到对应的列表中
        sse_list.append(estimator.inertia_)
        sc_list.append(silhouette_score(x,y_pred))
    #4.绘制图，看k
    plt.figure(figsize=(20,10))
    plt.plot(range(2,20),sse_list,label='SSE')
    plt.show()
    plt.figure(figsize=(20, 10))
    plt.plot(range(2,20),sc_list,label='SC')
    plt.show()
    #k=5
#2.定义函数，实现：模型训练，预测，评估
def dm02_train_predict_evaluate():
    df=pd.read_csv('data/customers.csv')
    x=df.iloc[:,3:5]
    # print(x.values)  [[ 15  39],[ 15  81],[ 16   6]]
    estimator = KMeans(n_clusters=5,max_iter=100,random_state=0)  #k=5是由sse已经sc找出来的
    estimator.fit(x)
    y_pred = estimator.predict(x)
    #绘制5个簇的 样本点 散点图
    plt.scatter(x.values[y_pred==0,0],x.values[y_pred==0,1]) #0号簇
    plt.scatter(x.values[y_pred == 1, 0], x.values[y_pred == 1, 1])  # 1号簇
    plt.scatter(x.values[y_pred == 2, 0], x.values[y_pred == 2, 1])  # 2号簇
    plt.scatter(x.values[y_pred == 3, 0], x.values[y_pred == 3, 1])  # 3号簇
    plt.scatter(x.values[y_pred == 4, 0], x.values[y_pred == 4, 1] )  # 4号簇
    #绘制5个簇的 质心 散点图
    plt.scatter(estimator.cluster_centers_[:,0],estimator.cluster_centers_[:,1],c='black')
    plt.title('cluster of customers')
    plt.xlabel('annual income')
    plt.ylabel('spending score(1-100)')
    plt.legend(loc="lower right ")
    plt.show()





if __name__ == '__main__':
    # dm01_find_k()
    dm02_train_predict_evaluate()













