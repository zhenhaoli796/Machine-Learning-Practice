"""
kmeans简介：
    它属于 无监督 学习，有特征，无标签，根据样本的相似性进行划分

"""
import matplotlib
matplotlib.use('TkAgg')  # 强制切换成稳定的画图后端
from sklearn.cluster import KMeans                      #聚类的api，采用指定质心
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs                 #默认按照正态分布生成数据集
from sklearn.metrics import calinski_harabasz_score     #评价指标，值越大，效果越好

#1.准备数据
#参1 样本数量  参2 特征数量  参3 样本标签分类    #参4 标准差 参5随机种子
x,y=make_blobs(n_samples=1000,n_features=2,centers=[[-1,-1],[0,0],[1,1],[2,2]],cluster_std=[0.4,0.3,0.2,0.1],random_state=0)
# print(x)
#2.绘图
#参1 横坐标，参2 纵坐标  参3颜色
# plt.scatter(x[:,0],x[:,1],c=y)
# plt.show()

#3.创建kmeans对象
#参1 聚类质心 参2质心的随机种子
estimator=KMeans(n_clusters=4,random_state=0)

#4.模型训练预测
y_pred = estimator.fit_predict(x)

#5.绘图
plt.scatter(x[:,0],x[:,1],c=y_pred)
plt.show()

#6.评级指标
print(calinski_harabasz_score(x,y_pred))  #越大越好
