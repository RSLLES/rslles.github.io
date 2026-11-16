---
title: "Optimizers for deep learning"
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
  - id: "lemarechal2012cauchy"
    title: "Cauchy and the Gradient Method"
    author: "Lemaréchal, Claude"
    year: 2012
    journal: "Optimization Stories"
    url: "https://content.ems.press/assets/public/full-texts/books/251/chapters/online-pdf/978-3-98547-540-7-chapter-4938.pdf"
  - id: "d2024we"
    title: "Why do we need weight decay in modern deep learning?"
    author: "D'Angelo, Francesco and Andriushchenko, Maksym and Varre, Aditya and Flammarion, Nicolas"
    year: 2024
    journal: "{{< venue NeurIPS >}}"
    url: "https://arxiv.org/pdf/2310.04415"
math_macros:
  - ["\\param", "\\vtheta"]
  - ["\\setparam", "\\Theta"]
  - ["\\lr", "\\alpha"]
  - ["\\mom", "\\beta"]
  - ["\\wd", "\\lambda"]
---

Efficient and scalable optimization techniques are the driving force behind the recent success of deep learning methods.
Yet, I had never taken the time to study them in details before.
I recently read about these, and decided to write a post to provide a simplified, high-level view of these tools, which I hope would benefit to all ML engineers and researchers not keen with this domain.

Consider a self-supervised training setup, where we have a dataset of observation-label pairs $\sD = \{(\vx_i, \vy_i)\}_{1 \leq i \leq N} \subset (\sX \times \sY)^N$, a class of functions $f_\param$ from $\sX$ to $\sY$ where $\param \in \setparam$ and a loss function $\ell: \sY^2 \to \R$. 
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
\param_{t+1} = \param_t - \lr \nabla_\param \Ls(\param_t), \label{gd}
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
\pdata = \sum_{(\vx, \vy) \in \sD} \delta_{(\vx, \vy)}. \label{}
$$
A Monte-Carlo estimatior of this expectation over a tuple $\vb \in \{1, \dots, N\}^b$ of $b$ indices is then
$$
\tilde \Ls(\param; \vb) = \frac{1}{b} \sum_{i \in \vb}^N \ell(f_\param(\vx_i), \vy_i). \label{}
$$
In ML wordings, $\left( (\vx_i, \vy_i) \right)_{ i \in \vb }$ is the *batch* and $b$ the *batch size*.
Injecting this approximation into {{< eqref "gd" >}} yields the *stochastic gradient descent* (SGD) update:
$$
\param_{t+1} = \param_t - \lr \nabla_\param \tilde \Ls(\param ; \vb), 
\; \text{with} \;
\vb \sim \uniform(\{ 1, \dots, N \}^b).
\label{sgd}
$$

And that's the heart of deep learning: **trading variance for computability, which has unlocked leveraging unprecendent amount of data**.
It has been shown to converge with a sufficiantly decreasing sequence of learning rates ($\sum \lr_t^2 < \infty$) ({{< citep "robbins1951stochastic" >}}).
A VERIFIER, CA SEMBLE BIZARRE QUAND MEME.

## Baked-in regularization: weight decay
For ill-posed problems, a natural regularization is the squared $\normltwo$-norm of the parameter, something known as the *Tikhonov* regularization ({{< citep "tikhonov1943stability" >}}).
The regularized problem of {{< eqref "problem" >}} then becomes

$$
\min_{\param \in \setparam} \; \Ls(\param) + \frac \wd 2 \norm{\param}_2^2, \label{wdproblem}
$$
where $\wd$ is called the *weight decay*.

Over the years, ML researchers have noticed that applying Tikonov regularization to the weights of a learned neural network provides better generalization performance, especially in the *over-parametrization* case, where the number of parameters is large (i.e. the equivalent of an ill-posed problem for NN).  

The gradient with respect to the new loss function in {{< eqref "wdproblem" >}} yields the following gradient update:
$$
\param_{t+1} = \param_t - \lr \left( \nabla_\param \Ls(\param_t) + \wd \param_t \right). \label{wd}
$$

A large value for $\wd$ lowers the magnitude of the learned weights.
To the best of my knowledge, the community hasn't settled on one explanation about the success of this regularization ({{< citep "d2024we" >}}).

## They see me rollin': Nesterov's acceleration

In Figure, I've animated GD over a toy 1D minimization problem with a non convex loss function $\Ls$.
The sequence of $\{\vtheta_t\}_{t \in \N}$ looks like the trajectory of a ball dropped from a mountain, rolling down to the bottom of the valley.
But in real life, such a ball would accelerate.
This analogy nicely illustrates *Nesterov's acceleration* idea: **the more you go down, the faster your should go**.
And this can prove useful: in the previous exmaple, building speed could help escaping the small local minima GD stopped into.

With physics notation, assume an object with coordinates $\vx$ is subject to a [scalar potential](https://en.wikipedia.org/wiki/Scalar_potential) $f$ with [viscosity](https://en.wikipedia.org/wiki/Viscosity) $b$. 
Newton's mechanic gives
$$
\ddot \vx = -\mom \dot \vx -\nabla f(\vx).
\label{newton}
$$
A first-order discretization with the substitutions
$ \begin{cases}
\ddot \vx &= (\dot \vx_{t+1} - \dot \vx_t) / \lr, \\
\dot \vx_{t+1} &= (\vx_{t+1} - \vx_t) / \lr, \\
\dot \vx_{t} &= ( \vx_{t} -  \vx_{t-1}) / \lr,
\end{cases} $ yields
$$
\vx_{t+1} = \vx_t - \mom \left( \vx_t - \vx_{t-1} \right) - \lr \nabla f(\vx_t).
\label{heavyball}
$$
This scheme is known as *Polyak’s heavy-ball method*.
*Nesterov’s accelerated gradient descent* (AGD) is similar, but computes the gradient at the point after the momentum update.
Formaly, with $\vtheta$ instead of $\vx$ and $\Ls$ instead of $f$, it reads
$$
\begin{cases}
\tilde \param_{t} = \param_{t} - \mom \left( \param_t - \param_{t-1} \right), \\ 
\param_{t+1} = \tilde \param_t - \lr \nabla_\param \Ls(\tilde \param_t),  
\end{cases} \label{agd}
$$
where $\mom$ is called the *momentum*.
Compare to gradient descent, it achieves a convergence rate of $1/t^2$ for smooth convex functions.

## From shared to individual learning rates: Adam(W)
The adam optimizer brings in two interesting ideas to tackle the weaknesses of vanilla SGD. First, because the stochasticity makes the update noisy: a specific batch could 

The original motivation of the authors was to adapte the learning rate, as in other methods.
However, modern study around Adam rather suggest that this update rather behave like a signed optimizer. Indee, if we set beta and beta to be 0, then the update becomes:

Why optimizing a neural network through this optimization step is a mistery: one guess is that it helps to uniformalize the distribution of the data, which helps for rare data, especially in heavy tailed scenarios:

AdamW appeared a few years later, and corrected the original implementation of the weight decay within Adam:

Adam and AdamW are now the workhouses of modern deep learning. Countless papers have studied their properties to various problem.

## Element-wise to matrix-aware: Muon
The latest major step, to the best of my knowledge, was Muon.
The core idea behind it is to acknoledge that 
