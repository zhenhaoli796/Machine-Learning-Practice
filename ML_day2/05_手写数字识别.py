"""
KNN手写数字识别
介绍：
    每张图片都是28*28像素组成，即csv中每一行数据都有784个像素点，表示图片的颜色，最终构成图像

"""
import matplotlib.pyplot as plt

# ========== 新增：修复后端兼容问题 ==========
import matplotlib
from sklearn.metrics import accuracy_score

# 强制使用TkAgg后端（通用兼容），也可以试 'Agg'/'Qt5Agg'
matplotlib.use('TkAgg')
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib
from collections import Counter

#1.定义函数，接收用户输入的索引，展示该索引对应的图片
def show_digit(idx):
    #1.读取数据
    df=pd.read_csv("D:/Pycharm/Pycharm num/ML_day2/手写数字识别.csv")

    #2.判断传入索引是否越界
    if idx<0 or idx>len(df)-1:
        print("索引越界")
        return
    #3.说明没有越界，正常获取数据
    x=df.iloc[:,1:]
    y=df.iloc[:,0]
    #4.查看用户传入的索引对应的图片是几
    print(f"用户传入的索引对应的图片是{y.iloc[idx]}")
    print(f"查看所有的标签分布情况{Counter(y)}")
    #5.查看用户传入索引对应的图片
    #print(x.iloc[idx].shape) #把784传成28*28
    #print(x.iloc[idx].values)
    #6.把784传成28*28
    x = x.iloc[idx].values.reshape(28,28)
    #print(x)
    #7具体绘制图
    plt.imshow(x,cmap='gray')    #灰度图
    plt.axis('off')             #关闭坐标
    plt.show()


#2.定义函数，训练模型，保存模型
def train_model():
    #1加载数据集
    df=pd.read_csv("D:/Pycharm/Pycharm num/ML_day2/手写数字识别.csv")
    #2数据预处理
    #2.1拆分出特征列
    x = df.iloc[:,1:]
    y = df.iloc[:,0]
    #2.3打印形状
    print(f"x的形状为{x.shape}")  #(42000, 784)
    print(f"y的形状是{y.shape}")    #(42000,)
    #2.4 对特征列（拆分前）进行归一化
    x=x/255
    #参1 特征列，参2标签列 参3分割比例 参4 随机种子 参5：参考y进行抽取，保证标签比例(数据均衡)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=22,stratify=y)



    #3.模型训练
    #3.1创建模型
    estimator = KNeighborsClassifier(n_neighbors=5)
    #3,2 训练模型
    estimator.fit(x_train, y_train)
    #4模型评估
    print(f"准确率：{estimator.score(x_test, y_test)}")
    print(f"准确率：{accuracy_score(y_test, estimator.predict(x_test))}")
    #5,保存模型
    #参1 模型对象  参2 模型保存路径
    joblib.dump(estimator,"D:/Pycharm/Pycharm num/ML_day2/my_model/手写数字识别.pkl")  #pickle文件：Python(pandas)独有文件类型
    print(f"模型保存成功")

#3.定义函数测试模型
def use_model():
    #1.加载图片
    x=plt.imread("D:/Pycharm/Pycharm num/ML_day2/demo.png") #28*28   png的imread结果在0到1直接不用归一化，jpg是0到255
    #2.绘制图
    plt.imshow(x,cmap='gray')
    plt.show()
    #3.加载模型
    estimator = joblib.load("D:/Pycharm/Pycharm num/ML_day2/my_model/手写数字识别.pkl")
    #4.模型预测
    # 4.1查看数据集转换
    print(x.shape)
    print(x.reshape(1,-1).shape)

    #4.2具体转换动作,记得：归一化  png的imread结果在0到1直接不用归一化，jpg是0到255
    x= x.reshape(1,-1)
    #4.3模型预测
    y_pred = estimator.predict(x)

    #5.打印结果
    print(y_pred)


#4.测试
if __name__ == '__main__':
     #show_digit()
     #train_model()
     use_model()







