Train().run()

1. get current position by using get_observation()
2. for loop start rollout
    2.1. predict action and critic value using neural network predict_action_and_critic_value() 
    2.2. apply_action to mujoco using given prediction
    2.3. assign "next_observation" with get current position by using get_observation() (for after action applied)
    2.4. check is terminated
    2.5. check is truncated 
    2.6. if terminated
            2.6.1 next_critic_value = 0
        else
            2.6.1 predict critic value only using predict_critic_value()
            2.6.2 update next_critic_value with predicted critic value
    2.7。append buffer store
    2.8. assign "observation" with next_observation
    2.9. if episode_finished
            2.9.1
    2.10.
    2.11. loop 2 until ROLLOUT_STEPS done
3. after rollout loop, extract buffer to tensor
4. calculate GAE (Generalized Adventage Estimation)
    4.1. 
5. update neural network using given batch, GAE and return batch
6. loop 1 - 6 
7. save checkpoint
        