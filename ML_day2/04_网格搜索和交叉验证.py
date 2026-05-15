"""
网格搜索和交叉验证

交叉验证解释：
    原理：
        把数据分成n分，例如分成4分 也叫4折交叉验证
        第一次：把第一份数据作为 验证集（测试集），其他作为训练集 获得准确率1
        第二次：把第二份数据作为 验证集（测试集），其他作为训练集 获得准确率2
        第三次：把第三份数据作为 验证集（测试集），其他作为训练集 获得准确率3
        第四次：把第四份数据作为 验证集（测试集），其他作为训练集 获得准确率4
        然后记录上述四次的准确率的平均值，作为模型最终 准确率

        假设第四次最好，则：用全部数据当作 验证集训练模型，再次使用测试集对模型测试
    目的：
        为了让模型最终验证结果更准确
网格搜索：
    目的：寻找最优超参
    原理：
        接收超参可能出现的值，然后针对每个超参进行交叉验证，获取最优超参组合
    超参数解释：
        需要手动录入的参数
大白话：
    网格搜索+交叉验证，本质上指的是GridSearchCV这个 API，它会帮助寻找最优超参

"""
# 导包
from sklearn.datasets import load_iris                              #加载鸢尾花数据集
from sklearn.model_selection import train_test_split,GridSearchCV   #分割测试集和训练集,寻找最优超参（网格搜索+交叉验证）
from sklearn.neighbors import KNeighborsClassifier                  #KNN分类
from sklearn.metrics import accuracy_score                          #模型评估
from sklearn.preprocessing import StandardScaler

#1.加载数据集
iris_data = load_iris()

#2.处理数据集，这里是切分训练集和测试集，比例8：2
x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=22)
#3.特征工程——特征预处理——特征标准化
#3.1创建标准化对象
transfer=StandardScaler()
#3.2对训练集和测试集的特征进行标准化
x_train=transfer.fit_transform(x_train)
x_test=transfer.transform(x_test)
#4.模型训练
#4.1
estimator=KNeighborsClassifier()#4.2 定义字典，记录超参可能出现的情况
param_dict={'n_neighbors':[i for i in range(1,11)],}
#4.3创建GridSearchCV对象————寻找最优超参，使用网格搜索+交叉验证方式
#参1：要计算最优超参的模型对象
#参2：该模型参数可能值
#参3：交叉验证的折数，这里的4折表示：每一个超参组合，都会进行4次交叉验证，这里共4*10=40次
#返回值estimator是处理后的模型对象
estimator=GridSearchCV(estimator=estimator,param_grid=param_dict,cv=4)
#4.4具体的模型训练
estimator.fit(x_train,y_train)
#4.5打印最优超参
print(f"最优评分{estimator.best_score_}")               #最优评分0.9583333333333334
print(f"最优超参组合{estimator.best_params_}")            #最优超参组合{'n_neighbors': 6}
print(f"最优的估计器对象{estimator.best_estimator_}")       #最优的估计器对象KNeighborsClassifier(n_neighbors=6)
print(f"具体的交叉验证结果{estimator.cv_results_}")

#5.模型评估
#5.1获取最优超参的模型对象
estimator=KNeighborsClassifier(n_neighbors=3)
#5.2模型训练
estimator.fit(x_train,y_train)
#5.3模型预测
y_pred=estimator.predict(x_test)
#5.4模型评估
# 1 直接评分：基于训练集特征和训练集标签
print(f"正确率（准确率）；{estimator.score(x_train, y_train)}")  # 将训练集放入模型中，产生标签与训练集标签对比
# 2 基于测试集特征和测试集预测结果
print(f"正确率（准确率）：{accuracy_score(y_test, y_pred)}")  # 将测试集结果与测试集标签比较

















