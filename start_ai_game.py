import pygame  # 导入pygame，用于处理事件和退出
import game.wrapped_flappy_bird as game
import numpy as np
from agent import Agent

ACTIONS = 2

def playGame():
    # 初始化游戏环境
    game_state = game.GameState()

    # 构建智能体
    my_agent = Agent()

    # 智能体和环境进行交互，获取初始帧
    x_t, r_0, terminal = game_state.frame_step(my_agent.do_nothing)

    # 记录步数
    t = 0
    while True:
        # --- 新增的退出逻辑 ---
        # 遍历所有pygame事件
        for event in pygame.event.get():
            # 如果点击了窗口的关闭按钮
            if event.type == pygame.QUIT:
                pygame.quit()  # 关闭pygame窗口
                return  # 退出playGame函数，从而结束程序
            
            # 如果按下了键盘上的某个键
            if event.type == pygame.KEYDOWN:
                # 如果按下的是ESC键
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()  # 关闭pygame窗口
                    return  # 退出程序
        # --- 退出逻辑结束 ---

        # 智能体根据当前帧做出决策
        readout_t, action_index, a_t = my_agent.make_decision(x_t)

        # 执行动作，获取下一个状态、奖励和是否结束的信息
        x_t1_colored, r_t, terminal = game_state.frame_step(a_t)

        # 更新当前状态为下一个状态
        x_t = x_t1_colored
        t += 1

        # 打印日志信息
        print("TIMESTEP", t, "/ ACTION", action_index, "/ REWARD", r_t, "/ Q_MAX %e" % np.max(readout_t))

def main():
    playGame()

if __name__ == '__main__':
    main()