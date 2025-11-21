import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()  # 禁用TF2特性，兼容1.x语法
import numpy as np
import cv2

ACTIONS = 2  # 有效动作数量（0：不动，1：跳跃）


def weight_variable(shape):
    initial = tf.compat.v1.truncated_normal(shape, stddev=0.01)  # 适配2.x
    return tf.Variable(initial)

def bias_variable(shape):
    initial = tf.compat.v1.constant(0.01, shape=shape)  # 适配2.x
    return tf.Variable(initial)

def conv2d(x, W, stride):
    """卷积操作（SAME填充）"""
    return tf.nn.conv2d(x, W, strides=[1, stride, stride, 1], padding="SAME")


def max_pool_2x2(x):
    """2x2最大池化（SAME填充）"""
    return tf.nn.max_pool(x, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding="SAME")


def createNetwork():
    """构建DQN卷积神经网络"""
    # 卷积层1：8x8卷积核，步长4，输入4通道（连续4帧图像），输出32通道
    W_conv1 = weight_variable([8, 8, 4, 32])
    b_conv1 = bias_variable([32])

    # 卷积层2：4x4卷积核，步长2，输入32通道，输出64通道
    W_conv2 = weight_variable([4, 4, 32, 64])
    b_conv2 = bias_variable([64])

    # 卷积层3：3x3卷积核，步长1，输入64通道，输出64通道
    W_conv3 = weight_variable([3, 3, 64, 64])
    b_conv3 = bias_variable([64])

    # 全连接层1：输入1600维（卷积层输出扁平化），输出512维
    W_fc1 = weight_variable([1600, 512])
    b_fc1 = bias_variable([512])

    # 输出层：输入512维，输出2维（对应两个动作的Q值）
    W_fc2 = weight_variable([512, ACTIONS])
    b_fc2 = bias_variable([ACTIONS])

    # 输入层：接收80x80x4的图像（4帧灰度图）
    s = tf.placeholder("float", [None, 80, 80, 4])

    # 隐藏层计算
    h_conv1 = tf.nn.relu(conv2d(s, W_conv1, 4) + b_conv1)
    h_pool1 = max_pool_2x2(h_conv1)

    h_conv2 = tf.nn.relu(conv2d(h_pool1, W_conv2, 2) + b_conv2)

    h_conv3 = tf.nn.relu(conv2d(h_conv2, W_conv3, 1) + b_conv3)
    h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])  # 扁平化卷积输出

    h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)

    # 输出层：每个动作的Q值
    readout = tf.matmul(h_fc1, W_fc2) + b_fc2

    return s, readout, h_fc1


def load_weights():
    sess = tf.InteractiveSession()
    saver = tf.train.Saver()
    # 替换过时的tf.initialize_all_variables()
    sess.run(tf.global_variables_initializer())  # 新版初始化方式
    checkpoint = tf.train.get_checkpoint_state("saved_networks")
    if checkpoint and checkpoint.model_checkpoint_path:
        saver.restore(sess, checkpoint.model_checkpoint_path)
        print("Successfully loaded:", checkpoint.model_checkpoint_path)
    else:
        print("Could not find old network weights")
    return sess


def do_nothing():
    """生成“不动”动作（初始状态使用）"""
    action = np.zeros(ACTIONS)
    action[0] = 1  # 索引0表示不动
    return action


class Agent(object):
    """Flappy Bird智能体类"""
    def __init__(self):
        # 构建网络并初始化会话
        self.s, self.readout, self.h_fc1 = createNetwork()
        self.sess = load_weights()
        # 初始化动作和状态
        self.do_nothing = do_nothing()
        self.s_t = None  # 存储连续4帧图像（状态）

    def make_decision(self, x_t):
        """根据当前帧图像生成动作"""
        # 图像预处理： resize到80x80 -> 转灰度图 -> 二值化
        x_t = cv2.cvtColor(cv2.resize(x_t, (80, 80)), cv2.COLOR_BGR2GRAY)
        _, x_t = cv2.threshold(x_t, 1, 255, cv2.THRESH_BINARY)
        # 将单帧图像转换为4帧状态（连续图像序列）
        state = self.image_to_frames(x_t)
        # 神经网络推理：获取每个动作的Q值
        readout_t = self.sess.run(self.readout, feed_dict={self.s: [state]})[0]
        # 选择Q值最大的动作（贪婪策略）
        action_index = np.argmax(readout_t)
        a_t = np.zeros(ACTIONS)
        a_t[action_index] = 1
        return readout_t, action_index, a_t

    def image_to_frames(self, x_t):
        """将单帧图像转换为4帧连续状态（用于网络输入）"""
        if self.s_t is None:
            # 初始状态：4次重复第一帧
            self.s_t = np.stack((x_t, x_t, x_t, x_t), axis=2)
        else:
            # 后续状态：新增当前帧，移除最早的一帧
            x_t = np.reshape(x_t, (80, 80, 1))
            self.s_t = np.append(x_t, self.s_t[:, :, :3], axis=2)
        return self.s_t