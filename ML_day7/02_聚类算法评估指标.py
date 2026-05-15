"""
演示聚类算法的评估指标,即SSE+ 肘部法，SC轮廓系数法,CH轮廓系数法
聚类算法评估指标
SSE：所有簇的所有样本到该簇心的误差平方和
    随着k值增加SSE值会逐渐减少
    SSE越小，说明越聚集
肘部法：K值增大SSE会变小，下降速度突然变缓的时候的k值为目标值

SC轮廓系数
    簇内 越小越好
    簇间 越大越好

CH 轮廓系数
    簇内 越小越好
    簇间 越大越好
    k值越小，代表簇内样本越聚集，内聚程度越高



"""
import os
os.environ['OMP_NUM_THREADS'] = '4'   #设置os程序不让报错

import matplotlib
matplotlib.use('TkAgg')
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score, silhouette_score


#1定义函数 演示SSE
def dm01_sse():
    #1.定义sse列表，记录每个k值的sse
    sse_list=[]
    #2生成数据集
    x,y=make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4,0.3,0.2,0.1],
        random_state=0
    )
    #3.for循环遍历，获取每个k值，计算对应的sse
    for k in range(1,100):
        #3.1创建kmean对象
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=0)
        #3.2训练模型
        estimator.fit(x)
        #3.3模型预测
        #3.4获取每个簇的sse值
        sse_value=estimator.inertia_
        #3.5把sse值添加到列表中
        sse_list.append(sse_value)

    #4数据可视化
    #4.1创建画布，指定画布尺寸
    plt.figure(figsize=(20,10))
    #4.2设置标题
    plt.title('SSE')
    #4.3设置x刻度
    plt.xticks(range(0,100,3))
    plt.plot(range(1,100),sse_list)   #参1 k值 参2 sse值
    plt.show()

#2.定义函数 演示SC轮廓系数法
def dm02_sc():
    #1.定义sc列表，记录每个k值的sc
    sc_list=[]
    #2生成数据集
    x,y=make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4,0.3,0.2,0.1],
        random_state=0
    )
    #3.for循环遍历，获取每个k值，计算对应的sc
    for k in range(2,100):    #考虑簇外，至少两个簇
        #3.1创建kmean对象
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=0)
        #3.2训练模型
        estimator.fit(x)
        #3.3模型预测
        y_pred=estimator.predict(x)
        #3.4获取每个簇的sc值
        sc_value=silhouette_score(x,y_pred)
        #3.5把sc值添加到列表中
        sc_list.append(sc_value)

    #4数据可视化
    #4.1创建画布，指定画布尺寸
    plt.figure(figsize=(20,10))
    #4.2设置标题
    plt.title('sc')
    #4.3设置x刻度
    plt.xticks(range(0,100,3))
    plt.plot(range(2,100),sc_list)   #参1 k值 参2 sc值
    plt.show()



#3.定义函数演示CH轮廓系数法
def dm03_ch():
    #1.定义ch列表，记录每个k值的ch
    ch_list=[]
    #2生成数据集
    x,y=make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4,0.3,0.2,0.1],
        random_state=0
    )
    #3.for循环遍历，获取每个k值，计算对应的ch
    for k in range(2,100):    #考虑簇外，至少两个簇
        #3.1创建kmean对象
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=0)
        #3.2训练模型
        estimator.fit(x)
        #3.3模型预测
        y_pred=estimator.predict(x)
        #3.4获取每个簇的ch值
        ch_value=calinski_harabasz_score(x,y_pred)
        #3.5把ch值添加到列表中
        ch_list.append(ch_value)

    #4数据可视化
    #4.1创建画布，指定画布尺寸
    plt.figure(figsize=(20,10))
    #4.2设置标题
    plt.title('ch')
    #4.3设置x刻度
    plt.xticks(range(0,100,3))
    plt.plot(range(2,100),ch_list)   #参1 k值 参2 ch值
    plt.show()





if __name__ == '__main__':
    # dm01_sse()
    # dm02_sc()
    dm03_ch()










