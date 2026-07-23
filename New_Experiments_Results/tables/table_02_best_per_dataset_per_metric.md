| Dataset                           | Acc                        | Prec                       | Rec                        | F1                         | AUC                 |
|:----------------------------------|:---------------------------|:---------------------------|:---------------------------|:---------------------------|:--------------------|
| Adult Income                      | leaky_relu (0.8617)        | sigmoid (0.7695)           | swish (0.6494)             | swish (0.6913)             | swish (0.9168)      |
| Bank Marketing                    | gelu (0.9101)              | centered_softplus (0.6540) | tanh_relu (0.5788)         | relu (0.5963)              | leaky_relu (0.9347) |
| Breast Cancer Wisconsin           | selu_snake (0.9690)        | x2_exp (0.9872)            | selu_snake (0.9583)        | selu_snake (0.9587)        | selu_snake (0.9911) |
| Credit Card Default               | centered_softplus (0.8252) | gelu (0.7046)              | centered_softplus (0.3822) | centered_softplus (0.4916) | tanh_relu (0.7824)  |
| Give Me Some Credit               | centered_softplus (0.8061) | selu_mish (0.6765)         | leaky_relu (0.5702)        | centered_softplus (0.5918) | mish (0.8485)       |
| Home Credit Default Risk          | elish (0.8251)             | selu (0.7102)              | centered_softplus (0.3732) | centered_softplus (0.4852) | tanh_relu (0.7818)  |
| Iris                              | selu_snake (0.8551)        | selu_snake (0.8833)        | selu_snake (0.8611)        | selu_snake (0.8565)        | x2_exp (0.9630)     |
| Otto Group Product Classification | tanh (0.7036)              | tanh (0.6998)              | selu (0.6822)              | selu (0.6851)              | tanh (0.9344)       |
| Santander Customer Transaction    | tanh (0.9994)              | selu (0.8823)              | tanh (0.7928)              | tanh (0.8258)              | elu (0.9763)        |
| Wine Quality                      | selu_mish (0.7528)         | x2_exp (0.7824)            | sigmoid (0.8177)           | selu_mish (0.7693)         | x2_exp (0.8422)     |