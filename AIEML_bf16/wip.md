| Function Name                     | Type         | Status | LaTeX Formula |
|----------------------------------|--------------|--------|---------------|
| Sigmoid (Logistic)               | Activation   | 🟢     | $\sigma(x) = \frac{1}{1 + e^{-x}}$ |
| Softmax                          | Activation   | 🟢     | $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$ |
| Softplus                         | Activation   | 🟢     | $\text{softplus}(x) = \log(1 + e^x)$ |
| ELU                              | Activation   | 🟢     | $\text{ELU}(x) = \begin{cases} x & x > 0 \\ \alpha(e^x - 1) & x \le 0 \end{cases}$ |
| SELU                             | Activation   | 🟢     | $\text{SELU}(x) = \lambda \begin{cases} x & x > 0 \\ \alpha(e^x - 1) & x \le 0 \end{cases}$ |
| Binary Cross-Entropy (BCE)       | Loss         | 🚧     | $L = -[y \log(p) + (1-y)\log(1-p)]$ |
| Categorical Cross-Entropy        | Loss         | 🚧     | $L = -\sum_i y_i \log(p_i)$ |
| Softmax Cross-Entropy (fused)    | Loss         | 🚧     | $L = -x_{y} + \log(\sum_j e^{x_j})$ |
| KL Divergence                    | Loss         | 🚧     | $D_{KL}(P||Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)}$ |
| Poisson Loss                     | Loss         | 🚧     | $L = \hat{y} - y \log(\hat{y})$ |
| Negative Log-Likelihood (NLL)    | Loss         | 🚧     | $L = -\log p(y)$ |
| Log-Sum-Exp                      | Core Pattern | 🚧     | $\log \sum_i e^{x_i}$ |
| Stabilized Softmax (pattern)     | Core Pattern | 🚧     | $\frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}$ |
