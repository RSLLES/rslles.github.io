---
title: "High-level view on optimizers for deep learning"
date: 2026-11-02
draft: true
bib:
  - id: "tikhonov1943stability"
    title: "On the stability of inverse problems"
    author: "Tikhonov, Andrey Nikolayevich and others"
    year: 1943
    journal: "Proceedings of the USSR Academy of Sciences"
    url: "https://cs.uwaterloo.ca/~y328yu/classics/Tikhonov43.pdf"
  - id: "robbins1951stochastic"
    title: "A Stochastic Approximation Method"
    author: "Robbins, Herbert and Monro, Sutton"
    year: 1951
    journal: "The Annals of Mathematical Statistics"
    url: "https://www.columbia.edu/~ww2040/8100F16/RM51.pdf"
  - id: "hanson1988comparing"
    title: "Comparing Biases for Minimal Network Construction with Back-Propagation"
    author: "Hanson, Stephen and Pratt, Lorien"
    year: 1988
    journal: "{{< venue NeurIPS >}}"
    url: "https://proceedings.neurips.cc/paper_files/paper/1988/file/1c9ac0159c94d8d0cbedc973445af2da-Paper.pdf"
  - id: "lemarechal2012cauchy"
    title: "Cauchy and the Gradient Method"
    author: "Lemaréchal, Claude"
    year: 2012
    journal: "Optimization Stories"
    url: "https://content.ems.press/assets/public/full-texts/books/251/chapters/online-pdf/978-3-98547-540-7-chapter-4938.pdf"
  - id: "duchi2011adaptive"
    title: "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization" 
    author: "Duchi, John and Hazan, Elad and Singer, Yoram"
    journal: "Journal of Machine Learning Research"
    year: 2011
    url: "https://jmlr.org/papers/volume12/duchi11a/duchi11a.pdf"
  - id: "hinton2012rmsprop"
    title: "Lecture 6.5 - RMSProp" 
    author: "Hinton, Geoffrey and Tieleman, Tijmen"
    journal: "COURSERA: Neural Networks for Machine Learning"
    year: 2012
    url: "https://www.youtube.com/watch?v=defQQqkXEfE"
  - id: "kingma2014adam"
    title: "Adam: A method for Stochastic Optimization" 
    author: "Kingma, Diederik P and Ba, Jimmy"
    journal: "{{< venue arXiv >}}"
    year: 2014
    url: "https://arxiv.org/pdf/1412.6980"
  - id: "loshchilov2017decoupled"
    title: "Decoupled Weight Decay Regularization"
    author: "Loshchilov, Ilya and Hutter, Frank"
    year: 2019
    journal: "{{< venue ICLR >}}"
    url: "https://arxiv.org/pdf/1711.05101"
  - id: "d2024we"
    title: "Why do we need weight decay in modern deep learning?"
    author: "D'Angelo, Francesco and Andriushchenko, Maksym and Varre, Aditya and Flammarion, Nicolas"
    year: 2024
    journal: "{{< venue NeurIPS >}}"
    url: "https://arxiv.org/pdf/2310.04415"
  - id: "kunstner2024heavy"
    title: "Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models"
    author: "Kunstner, Frederik and Milligan, Alan and Yadav, Robin and Schmidt, Mark and Bietti, Alberto"
    year: 2024
    journal: "{{< venue NeurIPS >}}"
    url: "https://arxiv.org/pdf/2402.19449v1"
  - id: "jordan2024muon"
    title: "Muon: An optimizer for hidden layers in neural networks"
    author: "Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy"
    year: 2024
    journal: "Personal blogpost"
    url: "https://kellerjordan.github.io/posts/muon/"
math_macros:
  - ["\\param", "\\vw"]
  - ["\\Param", "\\mW"]
  - ["\\setparam", "\\sW"]
  - ["\\dataset", "\\sD"]
  - ["\\lr", "\\alpha"]
  - ["\\mom", "\\beta"]
  - ["\\wd", "\\lambda"]
---

Efficient and scalable optimization techniques are the driving force behind the recent success of deep learning methods.
Yet, I had never taken the time to study them in details before.
I recently read about these, and decided to write a post to provide a simplified, high-level view of these tools, which I hope would benefit to all ML engineers and researchers not keen with this domain.

Consider a self-supervised training setup, where we have a dataset of observation-label pairs $\dataset = \{(\vx_i, \vy_i)\}_{1 \leq i \leq N} \subset (\sX \times \sY)^N$, a class of functions $f_\param$ from $\sX$ to $\sY$ where $\param \in \setparam$ and a loss function $\ell: \sY^2 \to \R$. 
We aim at solving the problem
$$
\min_{\param \in \setparam} \; \Ls(\param), 
\;\; \text{where} \;\; 
\Ls(\param) = \frac{1}{N} \sum_{i=1}^N \ell(f_\param(\vx_i), \vy_i).  \label{problem}
$$


## One idea to rule them all: (stochastic) gradient descent
The origins of gradient descent (GD) have been traced back to [Cauchy](https://en.wikipedia.org/wiki/Augustin-Louis_Cauchy) in the 19th century ({{< citep "lemarechal2012cauchy" >}}).
The problem of {{< eqref "problem" >}} is solved sequentially, with each step moving an estimate of the solution $\param_t$ towards the opposite of the  direction of the gradient:
$$
\param_{t+1} = \param_t - \lr \nabla \Ls(\param_t), \label{gd}
$$
where $\lr \in \R_+^*$ is called the *learning rate*. 
Gradient descent can be shown to converge to a *local minima* of $\Ls$, which is equivalent to the *global minima* for a convex function.
We can also prove that it has a $1/t$ convergence rate for smooth convex functions.

Computing $\nabla_\theta \Ls$ in {{< eqref "gd" >}} scales linearly with the size of the dataset $N$.
The core idea, that has unlocked the world of deep learning, is to adopt a **stochastic** points of view.
$\Ls$ can be rewritten as an expectation over a point mass distribution $\pdata$:
$$
\Ls(\param) = \E_{\pdata} \left[ \ell(f_\param(\rvx), \rvy) \right],
\; \text{where} \;
\pdata = \sum_{(\vx, \vy) \in \dataset} \delta_{(\vx, \vy)}. \label{}
$$
A Monte-Carlo estimatior of this expectation over a tuple $\vb \in \{1, \dots, N\}^b$ of $b$ indices is then
$$
\tilde \Ls(\param; \vb) = \frac{1}{b} \sum_{i \in \vb}^N \ell(f_\param(\vx_i), \vy_i). \label{}
$$
In ML wordings, $\left( (\vx_i, \vy_i) \right)_{ i \in \vb }$ is the *batch* and $b$ the *batch size*.
Injecting this approximation into {{< eqref "gd" >}} yields the *stochastic gradient descent* (SGD) update:
$$
\param_{t+1} = \param_t - \lr \nabla \tilde \Ls(\param ; \vb), 
\; \text{with} \;
\vb \sim \uniform(\{ 1, \dots, N \}^b).
\label{sgd}
$$

And that's the heart of deep learning: **trading variance for computability, which has unlocked leveraging unprecendent amount of data**.
It has been shown to converge with a sufficiantly decreasing sequence of learning rates ($\sum \lr_t^2 < \infty$) ({{< citep "robbins1951stochastic" >}}).
A VERIFIER, CA SEMBLE BIZARRE QUAND MEME.

## Baked-in regularization: weight decay
For ill-posed problems, a natural regularization is the squared $\normltwo$-norm of the parameter, something known as the *Tikhonov* regularization ({{< citep "tikhonov1943stability" >}}).
{{< citet "hanson1988comparing" >}} have proposed a Tikhonov-regularized version of {{< eqref "problem" >}} as
$$
\min_{\param \in \setparam} \; \Ls(\param) + \frac{\wd}{2} \norm{\param}_2^2, \label{wdproblem}
$$
where $\wd$ is called the *weight decay*.
This new regularized loss function yields the following gradient update:
$$
\param_{t+1} = \param_t - \lr \left( \nabla \Ls(\param_t) + \wd \param_t \right). \label{wd}
$$

A large value for $\wd$ lowers the magnitude of $\param$.
ML researchers have noticed that applying this regularization to the weights of a learned neural network provides better generalization performance, especially in the *over-parametrization* case, where the number of parameters is large (i.e. the equivalent of an ill-posed problem for NN).  
However, to the best of my knowledge, the community hasn't settled on one explanation about the success of this regularization ({{< citep "d2024we" >}}).

Note that the version I write shows *decoupled* weight decay, where $\wd$ is not normalized by $\lr$ in {{< eqref "wd" >}}.
This detail will be important later on. 

## They see me rollin': Nesterov's acceleration

In Figure, I've animated GD over a toy 1D minimization problem with a non convex loss function $\Ls$.
The sequence of $\{\vtheta_t\}_{t \in \N}$ looks like the trajectory of a ball dropped from a mountain, rolling down to the bottom of the valley.
But in real life, such a ball would accelerate.
This analogy nicely illustrates *Nesterov's acceleration* idea: **the more you go down, the faster your should go**.
And this can prove useful: in the previous exmaple, building speed could help escaping the small local minima GD stopped into.

With physics notation, assume an object with coordinates $\vx$ is subject to a [scalar potential](https://en.wikipedia.org/wiki/Scalar_potential) $f$ with [viscosity](https://en.wikipedia.org/wiki/Viscosity) $b$. 
Classical mechanic gives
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
\vx_{t+1} = \vx_t - (1 - bh) \left( \vx_t - \vx_{t-1} \right) - h^2 \nabla f(\vx_t).
\label{heavyball}
$$
This scheme is known as *Polyak’s heavy-ball method*.
*Nesterov’s accelerated gradient descent* (AGD) is similar, but computes the gradient at the point after the momentum update.
Formaly, with $\vx = \vtheta$, $f=\Ls$, $\lr = h^2$ and $\mom = (1-bh)$, it reads
$$
\begin{cases}
\tilde \param_{t} = \param_{t} - \mom \left( \param_t - \param_{t-1} \right), \\ 
\param_{t+1} = \tilde \param_t - \lr \nabla \Ls(\tilde \param_t),
\end{cases} \label{agd}
$$
where $\mom$ is called the *momentum*.
High viscosity ($b \gg 1$) gives $\beta \to 0$ ($h$ is small) and {{< eqref "newton" >}} becomes $\dot \vx \simeq -\frac{1}{b} \nabla f(\vx)$: we're back to plain GD!

This method achieves a convergence rate of $1/t^2$ for smooth convex functions.

## Per-weight normalization: AdaGrad and RMSProp
To the best of my knowledge, the next revolution came from {{< citet "duchi2011adaptive" >}} with AdaGrad.
Their idea is to normalize each gradient component to somehow uniformize the definition of learning rates among all.
For each scalar parameter $[\vtheta]_i$, their propose to use keep track of its $\normltwo$-norm over the course of the optimisation, i.e. $[\vv_t]_i = \sum_{\tau=0}^t \left[\nabla \Ls(\param_\tau) \right]_i^2$, and to use it to normalize their respective update:
$$
\begin{cases}
[\vv_t]_i = [\vv_{t-1}]_i + \left[\nabla \Ls(\param_t) \right]_i^2, \\
[\param_{t+1}]_i = [\param_t]_i - \frac{\lr}{\sqrt{[\vv_t ]_i}} \left[ \nabla \Ls(\param_t) \right]_i.
\end{cases} \label{adagrad}
$$
This operation makes **loss functions independent of their scale**: for $\eta > 0$, use $\eta \Ls$ instead of $\Ls$, and you get the same output!

{{< citet "hinton2012rmsprop" >}} then simplifies the process by switching the ever growing running sum $\vv_t$ by an exponential moving average (EMA), i.e. the first step of {{< eqref "adagrad" >}} becomes
$$
[\vv_t]_i = \gamma [\vv_{t-1}]_i + (1 - \gamma) \left[\nabla \Ls(\param_t) \right]_i^2. 
\label{rmsprop}
$$

But what if we push this idea of scale independence further... Imagine if the update stabilizes, or if $\gamma \to 0$: then, we'd have $[\vv_t]_i \simeq \left[\nabla \Ls(\param_t) \right]_i^2$, which means 
$$
[\param_{t+1}]_i \simeq [\param_t]_i - \lr \frac{\left[ \nabla \Ls(\param_t) \right]_i}{\sqrt{\left[\nabla \Ls(\param_t) \right]_i^2}}
\; \Rightarrow \;
\param_{t+1} \simeq \param_t - \lr \sign \left( \nabla \Ls(\param_t) \right),
\label{signdescent}
$$
where $\sign$ denoes the element-wise sign function.
RMSProp is then a **smooth approximation of sign gradient descent**, where the magnitude of the gradient is irrelevant: only the sign of the update matters.

## The best of both worlds: Adam(W)
The initial motivation behind Adam ({{< citep "kingma2014adam" >}}) was to merge the adaptive learning rate of RMSProp with the momentum update of Nesterov's SGD.
They uniformize everything with two running estimates by EMA: one for the first moment $\vm_t$ --- corresponding to Nesterov's momentum --- with devay $\beta_1$, and another one for the "uncentered second moment" $\vv_t$ --- corresponding to RMSProp's normalization constant --- with decay $\beta_2$.
Finally, they add a small unbiasing step, as EMA tends to bias the results towards 0.
The resulting algorithm is
$$
\begin{alignedat}{2}
\vm_t &= \beta_1 \vm_{t-1} + (1 - \beta_1) \nabla \Ls(\param_t), 
&& \enspace \text{// Nesterov} \\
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
And that's the algorithm that has been rulling over deep learning for the past $\sim$15 years at the time of this post:
a clever combination of two previous ideas.

Notice how even more striking the sign gradient descent approximation is to Adam:
for $[\tilde \vm_t]_i^2 \simeq [\tilde \vv_t]_i$, we get back to {{< eqref "signdescent" >}}!
And indeed, many works have shown that Adam shows similar behavior to sign gradient descent at large batch size.

A plausible explanation of *why* sign gradient descent --- thus Adam --- may be helpful comes from {{< citet "kunstner2024heavy" >}}.
Consider the following toy setup:
we've got a dataset $\dataset$ containing $K$ distinct words, in the form of tokens $\R^d$, appearing with respective frequencies $\vpi = (\pi_1, \dots, \pi_K)$.
We are trying to learn this vocabulary, hence we set $f_\Param(\vx) = \Param = \begin{pmatrix} \param_1, \dots \param_K \end{pmatrix} \in \R^{K \times d}$ (we've got no input), 
and $\ell\left(\Param, \vy_i\right) = \frac12 \norm{\vw_i - \vy_i}_2^2$. 
Our global loss function is then
$$
\Ls \left(\Param \right) = \sum_{i=1}^K \pi_i \ell\left(\Param, y\right) 
\Rightarrow
\nabla \Ls(\param_i) = \vpi_i \param_i,
\label{}
$$
for $1 \leq i \leq K$. {{< eqref "signdescent" >}} then becomes
$$
\param_{i,t+1} = \param_{i,t} - \lr \sign \left( \vpi_i \param_{i,t} \right) = \param_{i,t} - \lr \sign \left(\param_{i,t} \right), 
\label{}
$$
as $\pi_i > 0$.
The conclusion is that **sign descent gets ride of data unbalancy when learning vocabularies**, which seems to be helpful for LLM:
language is a heavy-tailed distribution, thus thanks to Adam, rare words provide updates as strong as their more frequent counterparts. 

AdamW ({{< citep "loshchilov2017decoupled" >}}) appeared a few years later to complete (I should say correcte) Adam with the third idea we've seen: the decoupled weight decay of {{< eqref "wd" >}}:
$$
\begin{alignedat}{2}
&\vdots
&& \enspace \text{// Adam until update} \\
[\param_{t+1}]_i &= [\param_t]_i - \lr \left( \frac{[\tilde \vm_t]_i}{\sqrt{[\tilde \vv_t ]_i}} + \wd \param_t \right).
&& \enspace \text{// weight decay update}
\end{alignedat}
\label{adam}
$$
At the time of writing this post, AdamW's almost ubiquotous in the domain, and consider the gold standard default for almost all deep learning projects.

## Element-wise to matrix-aware: Muon
But a raising challenger to AdamW --- especially in the LLM community --- is slowly showing up.
The contester, named **Muon**, has been proposed by {{< citet "jordan2024muon" >}}, and brings a new idea to the table:
**not all weights are independent.** 
Some are tightly related to each other as they belong to a shared, single object: **their matrix**. 

We've seen that Adam performance for LLMs can be explained through its sign descent behavior.
It keeps directions, not magnitude.
For a matrix $\mM$, we can use singular values decomposition to write it as $\mM= \mU \mSigma \mV^T$, where $\mU$ and $\mV$ are unitary matrix (i.e. the directions) and $\mSigma$ is a rectangular diagonal matrix with the singular values (i.e. the magnitudes).

Hence, if we interprete the parameters $\param$ as a flatten matrix $\Param$, then it's gradient $\nabla \Ls(\param)$ can also be interpreted as a matrix.
Applying the direction vs magnitude interpretation of sign gradient descent ({{< eqref "signdescent" >}}) would then creates:
$$
\begin{alignedat}{2}
\mU_t, \mSigma_t, \mV_t &= \operatorname{SVD}\left( \operatorname{as\_matrix}\left( \nabla \Ls(\param_t) \right) \right), \\
\param_{t+1} &= \param_t - \operatorname{as\_vector}\left( \lr \mU_t \mV_t^T \right).
\end{alignedat}
\label{muonsimple}
$$
In other words, we've replace the per-element $\sign$ with swapping $\mSigma_t$ by $I$ in the SVD of the "gradient" of the matrix of weights $\Param$!