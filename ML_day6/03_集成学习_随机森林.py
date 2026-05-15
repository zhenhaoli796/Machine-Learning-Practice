"""
集成学习 Bagging思想 随机森林
 集成学习：
        把多个弱学习器，组成一个强学习器的过程
 bagging思想：
        1.有放回的随机抽样
        2.平权投票
        3.可以同时执行
 boosting思想：
        1.每次训练都使用全部样本
        2.加权投票 预测正确 权重降低
 随机森林：
        1.每个弱学习器都是CART树（都是二叉树）
        2.有放回的随机抽样，平权投票

"""
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

#1.加载数据
df=pd.read_csv('data/titanic_train.csv')
#df.info()

#2.数据预处理
#2.1抽取特征和标签
x=df[['Pclass','Sex','Age']].copy()
y=df['Survived']
#2.2空值处理
x['Age'] = x['Age'].fillna(x['Age'].mean(), inplace=True)
#2.3热编码
x=pd.get_dummies(x)
#2.4划分
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=23)
#3.特征工程

#4.模型训练
#4.1创建决策树对象，演示单一决策树
estimator1=DecisionTreeClassifier()
estimator2=RandomForestClassifier()    #n_estimators=100,max_depth=None,弱学习器有100个树，树的深度不受限制
#4.2模型预测
estimator1.fit(x_train,y_train)
estimator2.fit(x_train,y_train)
#5.模型预测
# y_pred=estimator1.predict(x_test)
# print(y_pred)
y_pred=estimator2.predict(x_test)

#6.模型评估
# print(estimator1.score(x_test,y_test))
print(estimator2.score(x_test,y_test))

# 随机森林算法采用网格搜索
#4.1 创建模型对象
estimator3=RandomForestClassifier()
estimator3.fit(x_train,y_train)  #记得先训练一次

# 4.2 参数准备
params={'n_estimators':[30,50,60,90,110],'max_depth':[2,3,5,7]}
#4.3 创建网格搜索对象 结合交叉验证
gs_estimator=GridSearchCV(estimator3,param_grid=params,cv=2)
#4.4模型训练
gs_estimator.fit(x_train,y_train)
#4.5 预测
y_pred3=gs_estimator.predict(x_test)
# print(y_pred)
print(gs_estimator.score(x_test,y_test))
#4.6获取最佳参数
print(gs_estimator.best_params_)
print(estimator3.score(x_test,y_test))
print(gs_estimator.cv_results_)















