import numpy as np


class SVM:
    def __init__(self, features: int):
        """
        初始化svm的初值
        Args:
            features: 输入数据的维度
        """
        # 改进初始化：使用小的随机值而不是全零，避免对称问题
        self.w = np.random.randn(features, 1) * 0.001
        self.b = np.zeros(1)
        self.lambda_ = 0

    def pegasos(self, train, test, C, T, f, loss_type='hinge'):
        """
        佩加索斯算法
        Args:
            train: 训练数据
            test: 测试数据
            C: 超参
            T: 训练总轮数
            f: 设定何时画图，建议能整除T
            loss_type: 损失函数类型

        Returns:
            i_list: 保存数据时的训练轮数
            fun_list: 目标函数值
            acc_list: 准确率
        """
        train_x = train['X']  # 4000*1899
        train_y = train['y']  # 4000*1

        test_x = test['Xtest']  # 1000*1899
        test_y = test['ytest']  # 1000*1

        num_train = train_x.shape[0]  # 4000

        lambda_ = 1 / (num_train * C)  # 初始化超参lambda_
        self.lambda_ = lambda_

        i_list = []
        fun_list = []
        acc_list = []

        # 简化数据处理，先不进行标准化，确保基础算法正确
        train_x_normalized = train_x.astype(np.float64)
        test_x_normalized = test_x.astype(np.float64)
        
        # 转换标签形状确保维度正确
        train_y = train_y.reshape(-1, 1)
        test_y = test_y.reshape(-1, 1)

        # 随机训练循环
        for i in range(1, T + 1):
            # 使用更稳定的学习率调度
            eta_t = 1.0 / (self.lambda_ * i)

            # 随机选择样本
            choose = np.random.randint(0, num_train)
            x_choose = train_x_normalized[[choose]].T  # 1899*1
            y_choose = train_y[choose]

            # 根据不同的loss选择更新w, b
            if loss_type == 'hinge':
                # 计算当前样本的预测值
                prediction = np.dot(x_choose.T, self.w)[0, 0] + self.b[0]
                margin = y_choose * prediction
                
                # 修正的Pegasos更新规则，确保梯度方向正确
                if margin < 1:
                    # 违反KKT条件时的更新
                    # 注意：Pegasos算法中，C应该是学习率的一部分
                    self.w = (1 - eta_t * self.lambda_) * self.w + eta_t * y_choose * x_choose
                    self.b = self.b + eta_t * y_choose
                else:
                    # 满足KKT条件时，只更新正则项
                    self.w = (1 - eta_t * self.lambda_) * self.w
            elif loss_type == 'exp':
                # 稳定的exp损失函数实现，避免指数爆炸
                # 使用类似hinge损失的更新策略，但根据错误程度调整更新强度
                prediction = np.dot(x_choose.T, self.w)[0, 0] + self.b[0]
                margin = y_choose * prediction
                
                # 计算损失影响因子，但避免直接使用指数
                # 使用分段函数近似exp损失的梯度
                if margin < 0:  # 错误分类的样本
                    # 对于错误分类的样本，使用较大的更新
                    influence = 2.0  # 强更新
                elif margin < 1:  # 边界附近的样本
                    # 对于边界附近的样本，使用中等更新
                    influence = 1.0  # 标准更新
                elif margin < 2:  # 较好分类但不够确信的样本
                    influence = 0.5  # 弱更新
                else:  # 确信分类的样本
                    influence = 0.1  # 极弱更新
                
                # 使用改进的梯度更新公式，结合指数损失的特性
                # 这里不直接计算exp，而是使用近似的影响因子
                effective_eta = eta_t * influence
                self.w = (1 - eta_t * self.lambda_) * self.w + effective_eta * y_choose * x_choose
                self.b = self.b + effective_eta * y_choose
                
                # 更强的权重裁剪，防止权重过大
                w_norm = np.linalg.norm(self.w)
                if w_norm > 10:  # 更小的最大范数限制
                    self.w = self.w * (10 / w_norm)
                
                # 偏置项裁剪，防止偏置过大
                self.b = np.clip(self.b, -100, 100)
            elif loss_type == 'log':
                # 优化的对数损失函数实现
                prediction = np.dot(x_choose.T, self.w)[0, 0] + self.b[0]
                margin = y_choose * prediction
                
                # 基于margin值的分段梯度更新策略
                if margin < 0:  # 错误分类的样本
                    influence = 2.0  # 强更新
                elif margin < 1:  # 边界附近的样本
                    influence = 1.0  # 标准更新
                elif margin < 2:  # 较好分类但不够确信的样本
                    influence = 0.5  # 弱更新
                else:  # 确信分类的样本
                    influence = 0.1  # 极弱更新
                
                # 数值稳定的sigmoid函数
                if margin > 0:
                    sigmoid = 1.0 / (1.0 + np.exp(-min(margin, 100)))
                else:
                    sigmoid = np.exp(min(margin, 100)) / (1.0 + np.exp(min(margin, 100)))
                
                # 使用自适应影响因子的梯度更新
                effective_eta = eta_t * influence
                gradient = y_choose * (1 - sigmoid)
                
                self.w = (1 - eta_t * self.lambda_) * self.w + effective_eta * gradient * x_choose
                self.b = self.b + effective_eta * gradient
                
                # 权重裁剪，防止权重过大
                w_norm = np.linalg.norm(self.w)
                if w_norm > 10:  # 限制权重范数
                    self.w = self.w * (10 / w_norm)
                
                # 偏置项裁剪，防止偏置过大
                self.b = np.clip(self.b, -100, 100)
            else:
                raise ValueError('loss_type value error')

            if i % f == 0:
                i_list.append(i)
                fun_now = self.func(train_x_normalized, train_y, loss_type)
                fun_list.append(fun_now)
                acc_now = self.acc(test_x_normalized, test_y)
                acc_list.append(acc_now)
                
                # 添加调试信息，检查权重和偏置的更新情况
                if i % (f * 2) == 0:
                    w_norm = np.linalg.norm(self.w)
                    b_value = self.b[0]
                    print(f'  调试: w_norm={w_norm:.6f}, b={b_value:.6f}')
                    
                    # 检查是否有预测变化
                    sample_preds = np.dot(test_x_normalized[:5], self.w) + self.b
                    sample_labels = test_y[:5]
                    print(f'  样本预测: {sample_preds.flatten()[:5]}')
                    print(f'  真实标签: {sample_labels.flatten()[:5]}')
                
                print('Epoch: {}, func: {:.4f}, acc: {:.2f}%'.format(i, fun_now, acc_now))

        # 处理f不能整除T时的情况
        if T % f != 0:
            i_list.append(T)
            fun_now = self.func(train_x_normalized, train_y, loss_type)
            fun_list.append(fun_now)
            acc_now = self.acc(test_x_normalized, test_y)
            acc_list.append(acc_now)
            print('Epoch: {}, func: {:.4f}, acc: {:2f}%'.format(T, fun_now, acc_now))

        return i_list, fun_list, acc_list

    def func(self, data_x, data_y, loss_type='exp'):
        """
        根据当前w，b值计算给定数据上目标函数的平均值
        Args:
            data_x:数据
            data_y:真值
            loss_type:损失函数类型

        Returns:
            返回计算出的平均值
        """
        # 确保数据维度正确
        if data_y.ndim == 1:
            data_y = data_y.reshape(-1, 1)
            
        # 使用向量化计算提高效率和数值稳定性
        predictions = np.dot(data_x, self.w) + self.b  # 批量预测
        
        if loss_type == 'hinge':
            # hinge损失函数: max(0, 1 - y*(w^T x + b))
            margins = data_y * predictions
            losses = np.maximum(0, 1 - margins)
        elif loss_type == 'exp':
            # exp损失函数: exp(-y*(w^T x + b))
            exponents = -data_y * predictions
            exponents = np.clip(exponents, -709, 709)  # 避免溢出
            losses = np.exp(exponents)
        elif loss_type == 'log':
            # log损失函数: log(1 + exp(-y*(w^T x + b)))
            z = -data_y * predictions
            # 使用数值稳定的方式计算log_loss
            mask = z > 0
            losses = np.zeros_like(z)
            losses[mask] = np.log(1 + np.exp(-z[mask]))
            losses[~mask] = -z[~mask] + np.log(1 + np.exp(z[~mask]))
        else:
            raise ValueError('loss_type value error')
        
        # 计算平均损失和正则项
        avg_loss = np.mean(losses)
        regularization = self.lambda_ * np.dot(self.w.T, self.w) / 2
        
        return avg_loss + regularization[0, 0]

    def acc(self, data_x, data_y):
        """
        计算SVM在给定数据上的准确率，
        默认乘以100
        Args:
            data_x: 数据
            data_y: 真值

        Returns:
            计算出的准确率
        """
        # 确保数据维度正确
        if data_y.ndim == 1:
            data_y = data_y.reshape(-1, 1)
        
        # 使用向量化计算提高效率
        predictions = np.dot(data_x, self.w) + self.b
        
        # 统计预测正负类的数量
        pred_positive = np.sum(predictions > 0)
        pred_negative = np.sum(predictions < 0)
        
        # 判断预测结果与真实标签是否同号
        correct = np.sum((predictions * data_y) > 0)
        acc = 100.0 * correct / data_x.shape[0]
        
        # 添加调试信息，检查是否所有预测都一样
        if pred_positive == 0 or pred_negative == 0:
            print(f"警告: 所有预测相同 - 正类数: {pred_positive}, 负类数: {pred_negative}")
            
        return acc
