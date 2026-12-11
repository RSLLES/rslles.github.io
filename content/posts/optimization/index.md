---
title: "A high-level view of optimizers for deep learning"
date: 2026-11-29
lastmod: 2026-12-11
draft: false
bib:
  - id: "tikhonov1943stability"
    author: "Tikhonov, Andrey Nikolayevich"
    journal: "Proceedings of the USSR Academy of Sciences"
    title: "On the stability of inverse problems"
    url: "https://cs.uwaterloo.ca/~y328yu/classics/Tikhonov43.pdf"
    year: 1943
  - id: "robbins1951stochastic"
    author: "Robbins, Herbert and Monro, Sutton"
    journal: "The Annals of Mathematical Statistics"
    title: "A Stochastic Approximation Method"
    url: "https://www.columbia.edu/~ww2040/8100F16/RM51.pdf"
    year: 1951
  - id: "polyak1964some"
    author: "Polyak, Boris T"
    journal: "USSR Computational Mathematics and Mathematical Physics"
    title: "Some methods of speeding up the convergence of iteration methods"
    url: "https://www.sciencedirect.com/science/article/abs/pii/0041555364901375"
    year: 1964
  - id: "nesterov1983method"
    author: "Nesterov, Yurii"
    journal: "Proceedings of the USSR Academy of Sciences"
    title: "A method of solving a convex programming problem with convergence rate O(1/k²)"
    url: "https://www.mathnet.ru/eng/dan46009"
    year: 1983
  - id: "hanson1988comparing"
    author: "Hanson, Stephen and Pratt, Lorien"
    journal: "{{< venue NeurIPS >}}"
    title: "Comparing Biases for Minimal Network Construction with Back-Propagation"
    url: "https://proceedings.neurips.cc/paper_files/paper/1988/file/1c9ac0159c94d8d0cbedc973445af2da-Paper.pdf"
    year: 1988
  - id: "lemarechal2012cauchy"
    author: "Lemaréchal, Claude"
    journal: "Optimization Stories"
    title: "Cauchy and the Gradient Method"
    url: "https://content.ems.press/assets/public/full-texts/books/251/chapters/online-pdf/978-3-98547-540-7-chapter-4938.pdf"
    year: 2012
  - id: "duchi2011adaptive"
    author: "Duchi, John and Hazan, Elad and Singer, Yoram"
    journal: "Journal of Machine Learning Research"
    title: "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization" 
    url: "https://jmlr.org/papers/volume12/duchi11a/duchi11a.pdf"
    year: 2011
  - id: "hinton2012rmsprop"
    author: "Tieleman, Tijmen and Hinton, Geoffrey"
    journal: "COURSERA: Neural Networks for Machine Learning"
    title: "Lecture 6.5 - RMSProp" 
    url: "https://www.youtube.com/watch?v=defQQqkXEfE"
    year: 2012
  - id: "kingma2014adam"
    author: "Kingma, Diederik P and Ba, Jimmy"
    journal: "{{< venue ICLR >}}"
    title: "Adam: A Method for Stochastic Optimization" 
    url: "https://arxiv.org/pdf/1412.6980"
    year: 2015
  - id: "carlson2015preconditioned"
    author: "Carlson, David E. and Collins, Edo and Hsieh, Ya-Ping and Carin, Lawrence and Cevher, Volkan"
    journal: "{{< venue NeurIPS >}}"
    title: "Preconditioned Spectral Descent for Deep Learning"
    url: "https://proceedings.neurips.cc/paper_files/paper/2015/hash/f50a6c02a3fc5a3a5d4d9391f05f3efc-Abstract.html"
    year: 2015
  - id: "andrychowicz2016learning"
    author: "Andrychowicz, Marcin and Denil, Misha and Gómez Colmenarejo, Sergio and Hoffman, Matthew W and Pfau, David and Schaul, Tom and Shillingford, Brendan and De Freitas, Nando"
    journal: "{{< venue NeurIPS >}}"
    title: "Learning to learn by gradient descent by gradient descent"
    url: "https://arxiv.org/pdf/1606.04474"
    year: 2016
  - id: "loshchilov2017decoupled"
    author: "Loshchilov, Ilya and Hutter, Frank"
    journal: "{{< venue ICLR >}}"
    title: "Decoupled Weight Decay Regularization"
    url: "https://arxiv.org/pdf/1711.05101"
    year: 2019
  - id: "metz2022velo"
    author: "Metz, Luke and Harrison, James and Freeman, C. Daniel and Merchant, Amil and Beyer, Lucas and Bradbury, James and Agarwal, Naman and Poole, Ben and Mordatch, Igor and Roberts, Adam and Sohl-Dickstein, Jascha"
    journal: "{{< venue arXiv >}}"
    title: "VeLO: Training Versatile Learned Optimizers by Scaling Up"
    url: "https://arxiv.org/pdf/2211.09760"
    year: 2022
  - id: "d2024we"
    author: "D'Angelo, Francesco and Andriushchenko, Maksym and Varre, Aditya and Flammarion, Nicolas"
    journal: "{{< venue NeurIPS >}}"
    title: "Why do we need weight decay in modern deep learning?"
    url: "https://arxiv.org/pdf/2310.04415"
    year: 2024
  - id: kunstner2023noise
    author: "Kunstner, Frederik and Chen, Jacques and Lavington, Jonathan Wilder and Schmidt, Mark"
    journal: "{{< venue ICLR >}}"
    title: "Noise Is Not the Main Factor Behind the Gap Between SGD and Adam on Transformers, but Sign Descent Might Be"
    url: "https://arxiv.org/pdf/2304.13960"
    year: 2023
  - id: "kunstner2024heavy"
    author: "Kunstner, Frederik and Yadav, Robin and Milligan, Alan and Schmidt, Mark and Bietti, Alberto"
    journal: "{{< venue NeurIPS >}}"
    title: "Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models"
    url: "https://arxiv.org/pdf/2402.19449v2"
    year: 2024
  - id: "jordan2024muon"
    author: "Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy"
    journal: "Personal blog post"
    title: "Muon: An optimizer for hidden layers in neural networks"
    url: "https://kellerjordan.github.io/posts/muon/"
    year: 2024
  - id: "liu2025muon"
    author: "Liu, Jingyuan and Su, Jianlin and Yao, Xingcheng and Jiang, Zhejun and Lai, Guokun and Du, Yulun and Qin, Yidao and Xu, Weixin and Lu, Enzhe and Yan, Junjie and others"
    journal: "{{< venue arXiv >}}"
    title: "Muon is Scalable for LLM Training"
    url: "https://arxiv.org/pdf/2502.16982"
    year: 2025
  - id: "fan2026implicit"
    author: "Fan, Chen and Schmidt, Mark and Thrampoulidis, Christos"
    journal: "{{< venue NeurIPS >}}"
    title: "Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data"
    url: "https://arxiv.org/pdf/2502.04664"
    year: 2025
  - id: "moudgil2026celo2"
    author: "Moudgil, Abhinav and Knyazev, Boris and Belilovsky, Eugene"
    journal: "{{< venue ICLR >}}"
    title: "Celo2: Towards Learned Optimization Free Lunch"
    url: "https://arxiv.org/pdf/2602.19142"
    year: 2026
  - id: "zhou2026nedo"
    author: "Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He"
    journal: "Preprint"
    title: "Neural Deformable Optimizer"
    url: "https://zhoujingyu.com/nedo/"
    year: 2026

math_macros:
  - ["\\param", "\\vw"]
  - ["\\Param", "\\mW"]
  - ["\\setparam", "\\sW"]
  - ["\\dataset", "\\sD"]
  - ["\\lr", "\\alpha"]
  - ["\\mom", "\\beta"]
  - ["\\wd", "\\lambda"]
---
Among many factors, the success of deep learning tools in the past ~15 years has been enabled by efficient and scalable optimization techniques.
I recently took some time to read about them, and gathered my high-level understanding in this blog post.

Consider a supervised training setup: we've got a dataset of observation-label pairs $\dataset = \{(\vx_i, \vy_i)\}_{1 \leq i \leq N} \subset \sX \times \sY$, a family of functions $f_\param$ from $\sX$ to $\sY$ with $\param \in \setparam$, and a loss function $\ell: \sY^2 \to \R$. 
We seek to solve
$$
\min_{\param \in \setparam} \; \Ls(\param), 
\;\; \text{where} \;\; 
\Ls(\param) = \frac{1}{N} \sum_{i=1}^N \ell(f_\param(\vx_i), \vy_i).  \label{problem}
$$


## One idea to rule them all: (stochastic) gradient descent
The origins of gradient descent (GD) have been traced back to [Cauchy](https://en.wikipedia.org/wiki/Augustin-Louis_Cauchy) in the 19th century ({{< citep "lemarechal2012cauchy" >}}).
He proposed to solve {{< eqref "problem" >}} by sequentially moving an estimate of the solution $\param_t$ in the direction opposite of the gradient:
$$
\param_{t+1} = \param_t - \lr \nabla \Ls(\param_t), \label{gd}
$$
where $\lr > 0$ is called the *learning rate*. 
For $\Ls$ an $L$-smooth, convex function (i.e. $\nabla \Ls$ is $L$-Lipschitz), GD converges to a stationary point of $\Ls$ whenever $\alpha \leq 1/L$ with a $1/t$ convergence rate.

Computing $\nabla_\param \Ls$ in {{< eqref "gd" >}} scales linearly with the size of the dataset $N$, which can become prohibitive as $N$ grows.
The core idea that has unlocked the world of deep learning is to adopt a **stochastic** point of view.
Indeed, $\Ls$ can be rewritten as an expectation over the empirical distribution $\pdata$:
$$
\Ls(\param) = \E_{\pdata} \left[ \ell(f_\param(\rvx), \rvy) \right],
\; \text{where} \;
\pdata = \frac{1}{N}\sum_{(\vx, \vy) \in \dataset} \delta_{(\vx, \vy)}. \label{stochastic}
$$
Given a tuple $\vb$ of $b$ indices in $\{1, \dots, N\}$, a Monte-Carlo estimator of {{< eqref "stochastic" >}} is 
$$
\tilde \Ls(\param; \vb) = \frac{1}{b} \sum_{i \in \vb} \ell(f_\param(\vx_i), \vy_i). \label{}
$$
In ML terminology, $\left( (\vx_i, \vy_i) \right)_{ i \in \vb }$ is the *batch* and $b$ the *batch size*.
Injecting this approximation into {{< eqref "gd" >}} yields the *stochastic gradient descent* (SGD) update:
$$
\param_{t+1} = \param_t - \lr \nabla \tilde \Ls(\param_t ; \vb_t), 
\; \text{with} \;
\vb_t \sim \uniform(\{ 1, \dots, N \}^b).
\label{sgd}
$$

And that's the heart of deep learning: **this variance-for-compute trade-off made it possible to leverage unprecedented amounts of data**.
SGD has been shown to converge with a sequence of learning rates that decreases to zero, but not too fast ($\sum \lr_t = \infty$ and $\sum \lr_t^2 < \infty$, for example $\lr_t = 1/(t+1)$) ({{< citep "robbins1951stochastic" >}}).

## Baked-in regularization: weight decay
For ill-posed problems, a natural regularization is the squared $\normltwo$-norm of the parameter, something known as *Tikhonov's* regularization ({{< citep "tikhonov1943stability" >}}).
{{< citet "hanson1988comparing" >}} proposed a Tikhonov-regularized version of {{< eqref "problem" >}} as
$$
\min_{\param \in \setparam} \; \Ls(\param) + \frac{\wd}{2} \norm{\param}_2^2, \label{wdproblem}
$$
where $\wd$ is called the *weight decay*.
This new regularized loss function yields the following gradient update:
$$
\param_{t+1} = \param_t - \lr \left( \nabla \Ls(\param_t) + \wd \param_t \right). \label{wd}
$$

A large value for $\wd$ lowers the magnitude of $\param$.
ML researchers have noticed that applying this regularization when training a neural network improves generalization, especially in the *over-parametrized* regime, where the number of parameters is large (i.e. the equivalent of an ill-posed problem for neural networks).  
However, to the best of my knowledge, the community hasn't settled on a single explanation for the success of this regularization ({{< citep "d2024we" >}}).

## They see me rollin': Nesterov's acceleration

If you visualize the sequence $\{\param_t\}_{t \in \N}$ produced by GD, it looks like the trajectory of a ball dropped from a mountain and rolling down to the bottom of the valley.
And in real life, such a ball would **accelerate**.
This is the idea behind *Nesterov's acceleration*: **leverage past speed to go faster**.

In physics notation, assume an object with coordinates $\vx$ is subject to a [scalar potential](https://en.wikipedia.org/wiki/Scalar_potential) $f$ with [viscosity](https://en.wikipedia.org/wiki/Viscosity) $b$. 
Classical mechanics gives
$$
\ddot \vx = -b \dot \vx -\nabla f(\vx).
\label{newton}
$$
A finite-difference discretization with the substitutions
$ \begin{cases}
\ddot \vx &= (\dot \vx_{t+1} - \dot \vx_t) / h, \\
\dot \vx_{t+1} &= (\vx_{t+1} - \vx_t) / h, \\
\dot \vx_{t} &= ( \vx_{t} -  \vx_{t-1}) / h,
\end{cases} $ yields
$$
\vx_{t+1} = \vx_t + (1 - bh) \left( \vx_t - \vx_{t-1} \right) - h^2 \nabla f(\vx_t).
\label{heavyball}
$$
This scheme is known as *Polyak’s heavy-ball method* ({{< citep "polyak1964some" >}}).
*Nesterov’s accelerated gradient descent* (AGD) is similar, but computes the gradient at the point after the momentum update.
Formally, with $\vx = \param$, $f=\Ls$, $\lr = h^2$ and $\mom = (1-bh)$, it reads
$$
\begin{alignedat}{2}
\tilde \param_{t} &= \param_{t} + \mom \left( \param_t - \param_{t-1} \right),
&& \enspace \text{// momentum} \\
\param_{t+1} &= \tilde \param_t - \lr \nabla \Ls(\tilde \param_t),
&& \enspace \text{// gradient step}
\end{alignedat}
\label{agd}
$$
where $\mom$ is called the *momentum*.
As a sanity check, high viscosity (i.e. $bh \to 1$ with $h$ small) gives $\mom \to 0$: {{< eqref "newton" >}} becomes $\dot \vx \simeq -\frac{1}{b} \nabla f(\vx)$; we're back to plain GD!
With a well-chosen momentum schedule ($\mom_t = (t-1)/(t+2)$), {{< citet "nesterov1983method" >}} proved that AGD converges at a $1/t^2$ rate on smooth convex functions (versus $1/t$ for GD), which is optimal for first-order methods.

## Per-weight normalization: AdaGrad and RMSProp
To the best of my knowledge, the next revolution came from {{< citet "duchi2011adaptive" >}} with AdaGrad.
Their idea is to normalize each gradient component to somehow equalize the effective learning rate across parameters.
For each scalar parameter $[\param]_i$, they propose to keep track of the squared $\normltwo$-norm of its gradients over the course of the optimization, i.e. $[\vv_t]_i = \sum_{\tau=0}^t \left[\nabla \Ls(\param_\tau) \right]_i^2$, and to use it to normalize its update:
$$
\begin{alignedat}{2}
[\vv_t]_i &= [\vv_{t-1}]_i + \left[\nabla \Ls(\param_t) \right]_i^2,
&& \enspace \text{// running sum} \\
[\param_{t+1}]_i &= [\param_t]_i - \frac{\lr}{\sqrt{[\vv_t ]_i}} \left[ \nabla \Ls(\param_t) \right]_i.
&& \enspace \text{// update}
\end{alignedat}
\label{adagrad}
$$
This operation makes the **update invariant to the scale of the loss**: for $\eta > 0$, use $\eta \Ls$ instead of $\Ls$, and you get the same output!

{{< citet "hinton2012rmsprop" >}} then simplifies the process by replacing the ever-growing running sum $\vv_t$ with an exponential moving average (EMA), i.e. the first step of {{< eqref "adagrad" >}} becomes
$$
[\vv_t]_i = \mom [\vv_{t-1}]_i + (1 - \mom) \left[\nabla \Ls(\param_t) \right]_i^2. 
\label{rmsprop}
$$

But what if we push this idea of scale independence further... Imagine if the update stabilizes, or if $\mom \to 0$: then, we'd have $[\vv_t]_i \simeq \left[\nabla \Ls(\param_t) \right]_i^2$, which means 
$$
[\param_{t+1}]_i \simeq [\param_t]_i - \lr \frac{\left[ \nabla \Ls(\param_t) \right]_i}{\sqrt{\left[\nabla \Ls(\param_t) \right]_i^2}}
\; \Rightarrow \;
\param_{t+1} \simeq \param_t - \lr \sign \left( \nabla \Ls(\param_t) \right),
\label{signdescent}
$$
where $\sign$ denotes the element-wise sign function.
RMSProp is then a **smooth approximation of sign gradient descent**, where the magnitude of the gradient is irrelevant: only the sign of the update matters.

## The best of both worlds: Adam(W)
The initial motivation behind Adam ({{< citep "kingma2014adam" >}}) was to merge the adaptive learning rate of RMSProp with momentum.
They implement that with two running estimates computed by EMA: one for the first moment $\vm_t$ --- corresponding to the heavy-ball momentum --- with decay $\beta_1$, and another one for the "uncentered second moment" $\vv_t$ --- corresponding to RMSProp's normalization constant --- with decay $\beta_2$.
Finally, they add a small bias-correction step, as EMAs initialized at 0 are biased towards 0.
The resulting algorithm is
$$
\begin{alignedat}{2}
\vm_t &= \beta_1 \vm_{t-1} + (1 - \beta_1) \nabla \Ls(\param_t), 
&& \enspace \text{// Heavy-ball} \\
[\vv_t]_i &= \beta_2 [\vv_{t-1}]_i + (1 - \beta_2) \left[\nabla \Ls(\param_t) \right]_i^2,
&& \enspace \text{// RMSProp} \\
\tilde \vm_t &= \vm_t / (1 - \beta_1^t), 
&& \enspace \text{// unbiased } \vm_t \\
\tilde \vv_t &= \vv_t / (1 - \beta_2^t),
&& \enspace \text{// unbiased } \vv_t \\
[\param_{t+1}]_i &= [\param_t]_i - \lr \frac{[\tilde \vm_t]_i}{\sqrt{[\tilde \vv_t ]_i}}.
&& \enspace \text{// update}
\end{alignedat}
\label{adam}
$$
And that's the algorithm that has been ruling over deep learning for the past $\sim$12 years at the time of this post, which is nothing but the clever combination of two previous ideas.

The sign-descent approximation is even more striking for Adam:
for $[\tilde \vm_t]_i^2 \simeq [\tilde \vv_t]_i$, we get back to {{< eqref "signdescent" >}}!
And indeed, {{< citet "kunstner2023noise" >}} have shown that Adam behaves similarly to sign gradient descent at large batch size.

A plausible explanation of *why* sign gradient descent --- and thus Adam --- may be helpful comes from {{< citet "kunstner2024heavy" >}}.
Consider the following toy setup:
we've got a dataset $\dataset$ containing $K$ distinct words, represented as vectors in $\R^d$, appearing with respective frequencies $\vpi = (\pi_1, \dots, \pi_K)$.
We are trying to learn this vocabulary, hence we set $f_\Param(\vx) = \Param = \begin{pmatrix} \param_1 & \dots & \param_K \end{pmatrix}^T \in \R^{K \times d}$ (we've got no input), 
and $\ell\left(\Param, \vy_i\right) = \frac12 \norm{\param_i - \vy_i}_2^2$. 
Our global loss function is then
$$
\Ls \left(\Param \right) = \sum_{i=1}^K \pi_i \ell\left(\Param, \vy_i\right) 
\Rightarrow
\nabla_{\param_i} \Ls(\Param) = \pi_i \left( \param_i - \vy_i \right),
\label{}
$$
for $1 \leq i \leq K$. {{< eqref "signdescent" >}} then becomes
$$
\param_{i,t+1} = \param_{i,t} - \lr \sign \left( \pi_i \left( \param_{i,t} - \vy_i \right) \right) = \param_{i,t} - \lr \sign \left(\param_{i,t} - \vy_i \right), 
\label{}
$$
as $\pi_i > 0$.
The conclusion is that **sign descent gets rid of data imbalance when learning vocabularies**, which seems to be helpful for LLMs:
language follows a heavy-tailed distribution, so thanks to Adam, rare words provide updates as strong as their more frequent counterparts. 

AdamW ({{< citep "loshchilov2017decoupled" >}}) appeared a few years later to complete (I should say correct) Adam with the third idea we've seen: the weight decay of {{< eqref "wd" >}}, applied outside the adaptive normalization (hence *decoupled*):
$$
\begin{alignedat}{2}
&\vdots
&& \enspace \text{// Adam until update} \\
[\param_{t+1}]_i &= [\param_t]_i - \lr \left( \frac{[\tilde \vm_t]_i}{\sqrt{[\tilde \vv_t ]_i}} + \wd [\param_t]_i \right).
&& \enspace \text{// weight decay update}
\end{alignedat}
\label{adamw}
$$
At the time of writing this post, AdamW is almost ubiquitous in the field and is considered the gold-standard default for almost all deep learning projects.

## Element-wise to matrix-aware: Muon
But a rising challenger to AdamW --- especially in the LLM community --- is slowly showing up.
The contender, named **Muon**, was proposed by {{< citet "jordan2024muon" >}}, and brings a new idea to the table:
**not all weights are independent.** 
Some are tightly related to each other as they belong to a shared, single object: **their matrix**. 

We've seen that Adam's performance for LLMs can be explained through its sign-descent behavior.
It keeps directions, not magnitudes.
For a matrix $\mM$, we can use the singular value decomposition (SVD) to write it as $\mM= \mU \mSigma \mV^T$, where $\mU$ and $\mV$ are orthogonal matrices (i.e. the directions) and $\mSigma$ is a rectangular diagonal matrix with the singular values (i.e. the magnitudes).

Hence, if we interpret the parameters $\param$ as a flattened matrix $\Param$, then its gradient $\nabla \Ls(\param)$ can also be interpreted as a matrix.
Applying the direction-vs-magnitude interpretation of sign gradient descent ({{< eqref "signdescent" >}}) would then give:
$$
\begin{alignedat}{2}
\mU_t, \mSigma_t, \mV_t &= \operatorname{SVD}\left( \operatorname{as\_matrix}\left( \nabla \Ls(\param_t) \right) \right), \\
\param_{t+1} &= \param_t - \operatorname{as\_vector}\left( \lr \mU_t \mV_t^T \right).
\end{alignedat}
\label{muonsimple}
$$
In words, instead of taking the element-wise $\sign$, we replace $\mSigma_t$ with the identity $\mI$ in the SVD of the "gradient" of the matrix of weights $\Param$ ({{< citep "fan2026implicit" >}}).
This algorithm is called Spectral Descent ({{< citep "carlson2015preconditioned" >}}).

Obviously, computing the SVD is a major computational bottleneck.
Muon brings two things: it replaces exact orthogonalization with a few steps (typically 5) of the [Newton-Schulz](https://en.wikipedia.org/wiki/Matrix_sign_function#Newton%E2%80%93Schulz_iteration) algorithm (an application of [Newton's method](https://en.wikipedia.org/wiki/Newton's_method) to orthogonalization), and adds back our old friend: momentum!
By the way, Muon stands for *MomentUm Orthogonalized by Newton-Schulz*, so everything is in the name.

For a matrix parameter $\Param \in \R^{m \times n}$, flattened into a vector $\param$, a modern implementation of Muon is
$$
\begin{alignedat}{2}
\vm_t &= \beta_1 \vm_{t-1} + (1 - \beta_1) \nabla \Ls(\param_t), 
&& \enspace \text{// Heavy-ball} \\
\mO_t &= \operatorname{NewtonSchulz}_5\left( \operatorname{as\_matrix}\left( \vm_t \right) \right), 
&& \enspace \text{// } \mO_t \simeq \mU_t \mV_t^T \\
\tilde \vo_t &= 0.2 \sqrt{\max (m,n)} \operatorname{as\_vector} \left( \mO_t \right),
&& \enspace \text{// scale correction} \\
\param_{t+1} &= \param_t - \lr \left( \tilde \vo_t + \wd \param_t \right). 
&& \enspace \text{// weight decay update}
\end{alignedat}
\label{muon}
$$
where the $\operatorname{NewtonSchulz}_5$ routine is not the classical Newton-Schulz iteration, but $5$ iterations with tuned coefficients (it's not exact, but fast and good enough).
The version above comes from {{< citet "liu2025muon" >}}, who also add weight decay and make Muon's update scale compatible with AdamW's.
Indeed, Muon is typically paired with AdamW: the former handles the hidden-layer matrices, the latter the rest (embeddings, output head, normalization parameters).
In their implementation, the orthogonalized update $\mO_t$ has an RMS of $1/\sqrt{\max(m,n)}$, so the factor $0.2 \sqrt{\max(m,n)}$ rescales it to an RMS of $0.2$: a hand-tuned coefficient that empirically matches the typical RMS of AdamW's updates.

## Learning to optimize: VeLO
I couldn't help but finish this post with what I believe to be the extreme version of this work:
what if, instead of building handcrafted rules on top of GD with custom schedulers and everything, we could *learn an optimizer*?
In other words, what if we write the update scheme as 
$$
\param_{t+1} = \param_t - g_\theta \left( \param_t, \dots, \param_0, \nabla \Ls(\param_t), \dots, \nabla \Ls(\param_0)\right)
\label{metaopt}
$$
with a pre-learned $g_\theta$?

To the best of my knowledge, the modern form of this research area was popularized by {{< citet "andrychowicz2016learning" >}}.
As of 2026, the established champion is VeLO ({{< citep "metz2022velo" >}}), a large-scale attempt by Google.
There, $g_\theta$ is a small neural network that takes many things (momentum, second-moment, loss averages, LSTM hidden states, ...), and is trained by unrolling the optimization process for many different tasks and initializations:
$$
\Ls_\text{meta}(\theta) = \E_{\Ls \sim \text{tasks}, \param_0 \sim p_0} \left[ \Ls(\param_T) \right]
\; \text{where} \;
\param_{t+1} = \param_t - g_\theta(\dots),
\label{velo}
$$
for all $t$ in $\{0, \dots, T-1\}$.
The authors report that VeLO matches or outperforms tuned Adam, but falls behind beyond about 500M parameters or 200K steps and comes with a significant compute and memory cost.
At the time of writing, a promising newcomer is Celo2 ({{< citep "moudgil2026celo2" >}}), which seems to outperform VeLO and works with large models (trained a 1.3B LLM), at the cost of $5 \times$ SGD's memory (vs $3 \times$ for Adam). 
Interestingly, like Muon, it integrates the Newton-Schulz algorithm.

Generalization of $g_\theta$ to unseen tasks is the big challenge in this research area. 
But for specific problems where the domain is known, it has shown great performance improvement.
For example, a recent success appeared in cloth simulation: in this domain, simulating the next state requires solving an energy minimization problem, typically with a classical solver ([Newton's method](https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization), [L-BFGS](https://en.wikipedia.org/wiki/Limited-memory_BFGS), and others).
{{< citet "zhou2026nedo" >}} have proposed to tackle it via a learned optimizer, pre-trained with
$$
\Ls_\text{meta}(\theta) = \E_{\param \sim \text{states already visited}} \left[ \Ls \left( \param - g_\theta \left( \dots \right) \right) \right],
\label{nedo}
$$
where $\Ls$ is their energy term.
It has made the whole pipeline way faster with impressive results.

## Conclusion

After discovering all of these, I'm surprised by how they are all somehow connected to the same global ideas, which are basically to leverage past updates and to trust the direction, but not the magnitude.
Hopefully, the future of optimization will both sharpen our understanding of these tools --- why they work --- and enable new, more efficient optimization schemes, in terms of both speed and memory usage. 