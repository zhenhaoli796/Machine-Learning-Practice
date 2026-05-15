"""
混淆矩阵
用来描述 真实值 和预测值之间的关系
图解
                       预测标签（正）      预测标签（反）
    真实标签（正例）       真正例（TP）      伪反例（FN）
    真实标签（反例）       伪正例（FP）      真反例（TN）
精确率= tp/（tp+fp）
召回率= tp/(tp+fn)
F1值=2*精确率*召回率/(精确率+召回率)
"""
#导包
import pandas
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score

#已知有10个样本 6个恶行肿瘤（正例），4个良性肿瘤
#模型A预测结果  预测对了3个恶性肿瘤， 预测对了4个良性肿瘤
#模型B预测结果  预测对了6个恶性肿瘤，预测对了1个良性肿瘤

#1定义变量记录样本数据
y_train=['恶性','恶性','恶性','恶性','恶性','恶性','良性','良性','良性','良性']

#2，定义变量，记录A的预测结果
y_pred_A=['恶性','恶性','恶性','良性','良性','良性','良性','良性','良性','良性']
y_pred_B=['恶性','恶性','恶性','恶性','恶性','恶性','良性','恶性','恶性','恶性']

#3用标签标记正例反例
label=['恶性','良性']

#4针对真实值与模型A搭建混淆矩阵
confusion_matrix_A=confusion_matrix(y_train,y_pred_A,labels=label)
print(confusion_matrix_A)

#5.计算A模型的精确率，召回率，   F1值
print(f"精确率{precision_score(y_train,y_pred_A,pos_label='恶性')}")  #参1 真实值 参2预测值 参3 正例
print(f"召回率{recall_score(y_train,y_pred_A,pos_label='恶性')}")
print(f"F1值{f1_score(y_train,y_pred_A,pos_label='恶性')}")



