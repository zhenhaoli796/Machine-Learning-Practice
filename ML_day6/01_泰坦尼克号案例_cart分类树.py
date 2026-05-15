"""
演示cart分类树

"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # 强制换一个画图后端

#1.加载数据
data = pd.read_csv('data/titanic_train.csv')
# data.info()
#2.数据的预处理
#2.1提取特征和标签
x=data[['Pclass','Sex','Age']]
y=data['Survived']
# print(x.head(5),y.head(5))
#2.2发现age列有缺失，用平均值进行填充
x=x.copy()
x['Age'].fillna(x['Age'].mean(), inplace=True) #会报警告 但可以用
#2.3查看处理后的数据集
# x.info()
#2.4针对sex列进行热编码处理
x=pd.get_dummies(x,columns=['Sex'])
# x.info()
#2.5.划分训练集与测试集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

#3.特征工程

#4.模型训练
estimator = DecisionTreeClassifier(max_depth=10)  #绘制的树最多10层
estimator.fit(x_train, y_train)

#5.模型预测
y_pred = estimator.predict(x_test)
print(f'预测值为{y_pred}')
#6.模型评估
print(f'分类评估报告：\n{classification_report(y_test, y_pred)}')
#7.绘图
plt.figure(figsize=(30,20))   # 设置图片大小,30*100(dpi)*20*100=3000*2000
plot_tree(estimator,filled=False,max_depth=10) #参1 模型对象  参2是否用颜色填充  参3绘制决策树结构
plt.savefig('data/titanic_tree.png')
plt.show()











