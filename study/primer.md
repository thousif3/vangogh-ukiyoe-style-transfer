# Primer: the ideas this project needs, from zero

Read this first. It assumes you know no computer vision. Each idea has an everyday picture, then the proper name, then why the project needs it. Words in **bold** are in the glossary at the end. The notebook is `final_project.ipynb`; section numbers below point to its sections.

## 1. What is an image, to a computer?

A photograph is a grid of tiny squares (**pixels**). Each pixel stores three numbers, how much red, green and blue light it has, usually from 0 to 255. A 256 x 256 colour image is therefore three grids of 256 x 256 numbers. Everything in this project is arithmetic on such grids.

*Why it matters:* when the notebook says "the image is in [-1, 1]" or "in [0, 1]", it only means the same grid of numbers divided by 255 (and sometimes shifted). Networks like numbers near zero, metrics like numbers between 0 and 1.

## 2. What is a neural network, and what is "training"?

Think of a very large calculator with millions of adjustable dials (the **parameters** or **weights**). You give it an input (an image) and it gives an output (another image, or a probability). At first the dials are random, so the output is rubbish.

**Training** means: show many examples, measure how wrong the output is with a number called the **loss**, and turn every dial a tiny bit in the direction that makes the loss smaller. The rule for "which direction" comes from calculus (**backpropagation**), and the rule for "how far" is the **optimiser** (here Adam, with a **learning rate** of 0.0002 that sets the size of each turn). Do this for tens of thousands of steps and the calculator becomes useful.

*Course link:* topic 7, Deep Neural Networks (forward and backward propagation, optimisation).

## 3. Convolutions: how a network looks at a picture

A **convolution** slides a small window (for example 3 x 3 pixels) over the image and computes the same weighted sum at every position. A window with weights such as "left minus right" responds to vertical edges. A network stacks many of these, so early layers find edges and colours, later layers find textures and objects. A **residual block** keeps its input and adds a small learned correction (`y = x + f(x)`), which makes it possible to train deep stacks.

*Course link:* topics 4 and 5 (filtering, edges, gradients) and topic 8 (ResNet).

## 4. Generative models: networks that make pictures

A classifier looks at an image and says "cat". A **generative model** goes the other way and produces images. This project uses two families, both taught in topic 12 (Generative AI).

### 4a. GAN: the forger and the detective

A **GAN** (generative adversarial network) has two networks. The **generator** (forger) makes fake pictures. The **discriminator** (detective) is shown a mix of real and fake pictures and must say which is which. The detective learns to spot fakes. The forger is trained to fool the detective. They push each other to improve. Nobody ever tells the forger what a "correct" picture is; it only learns from the detective's reactions.

### 4b. CycleGAN: translating without pairs

We want to turn photos into Van Gogh-style paintings, but there is no Van Gogh version of any of my photos (no **paired** data). **CycleGAN** uses two forgers: one translates photo to painting, the other painting to photo. A round trip photo -> painting -> photo must return the original. That check is the **cycle-consistency loss**. It stops the forger from drawing something unrelated, because an unrelated picture could not be turned back into the original photo. An **identity loss** adds a second safety net: a painting given to the painting-maker should come out unchanged, which keeps colours from drifting.

### 4c. Diffusion: learning to remove static

Take a clean picture and add a little random noise ("static"), then more, until only noise is left. A **diffusion model** is trained to run this film backwards: given a noisy picture and how noisy it is, predict the noise, so that it can be subtracted. Run this from pure noise and a new picture appears. A **text prompt** can steer it: the network also receives an encoding of a sentence (made by **CLIP**'s text part), and with **classifier-free guidance** the denoising is pushed further towards what the sentence describes.

*Latent space:* Stable Diffusion does not work on pixels directly. A **VAE** (variational autoencoder: a learned compressor and decompressor) shrinks a 512 x 512 x 3 image into a 64 x 64 x 4 grid. All the noising and denoising happens on that small grid, which is faster. The VAE decoder turns the result back into a picture.

### 4d. SDEdit: style transfer with a diffusion model

Do not start from pure noise. Take the photo, add noise only up to a chosen level (the **strength**, from 0 to 1), and denoise with a prompt such as "painting by Van Gogh". Low strength: little noise, the photo's layout survives, the style changes a bit. High strength: a lot of noise, the model repaints more freely. This single knob is why the project can draw a whole *trade-off curve* between keeping the photo and changing the style.

## 5. How do you measure "good style transfer"?

The assignment names three things. Each needs a number you can defend.

- **Style quality: does it look like the target style?** *Gram matrix:* take the features a network computes for a picture, and record which features tend to appear together. That summary forgets where things are but keeps the "texture feel" (brush strokes versus smooth photo). The **Gram distance** compares this summary with the average of real paintings. The **painting probe** is a tiny classifier trained to tell real paintings from real photos; its output, "probability this is a painting", is a second opinion.
- **Content preservation: is it still the same scene?** *VGG content similarity:* VGG-19 is an older classification network whose middle layers summarise what is in a picture; compare the summary of the photo and of the output. *Edge correlation:* find outlines with the **Sobel** filter (a 3 x 3 filter that responds to brightness changes) and check that the outline maps of photo and output line up.
- **Coherence: does it look like one picture rather than a patchwork, without artefacts?** There is no perfect formula. The project uses two proxies (does the style look the same in all four quarters of the image; how much energy sits in very fine detail, such as noise or checkerboard patterns), calibrates them on real paintings and real photos.

Two honesty ideas to remember: *a metric must pass sanity tests* (a picture compared with itself must score perfectly), and *a metric must be calibrated* (what do real paintings score?). Without them a number means nothing.

## 6. Fair comparison ideas

- **Held-out data:** judge on images the models did not train on (the 64 test photos and held-out real paintings).
- **Matched content:** a GAN and a diffusion model can both look "stylised", but if one barely changed the photo and the other repainted everything, comparing their style scores is unfair. So the project compares them *at equal content preservation* (the rule was written down before looking at results).
- **Confidence interval (bootstrap):** an average over 64 photos is itself uncertain. Resample the photos with replacement thousands of times, average each time, and look at the middle 95 percent of those averages. If a difference's interval does not include zero, the difference is unlikely to be luck.
- **Controls:** a neutral prompt (no style words) and a guidance sweep show how much of the effect really comes from the style words.
- **Asymmetry to remember:** the GAN learned the style from hundreds of example paintings; the diffusion model got the style from a text name and from pretraining on billions of images. That is part of what is being compared, not a flaw to hide.

## 7. Glossary

| Term | Meaning |
|---|---|
| Pixel | One square of an image, holding red, green, blue numbers |
| Parameter, weight | An adjustable number inside a network |
| Loss | A number measuring how wrong the network is; training makes it small |
| Epoch, step | One pass over the data; one update of the dials |
| Generator, discriminator | Forger and detective in a GAN |
| Cycle consistency | Translate there and back; you must recover the original |
| PatchGAN | A detective that scores each 70 x 70 patch rather than the whole image |
| LSGAN | Least-squares GAN: detective targets 1 (real) and 0 (fake) with squared error |
| Instance normalisation | Rescales each channel of each image to zero mean, unit variance |
| Residual block | Computes `x + f(x)` |
| bf16 | A 16-bit number format that makes training faster |
| Diffusion | Learn to remove noise step by step |
| Timestep t | How noisy the picture is (0 clean, 999 pure noise) |
| a_t (alpha-bar) | How much of the clean signal is left at noise level t |
| DDIM | A deterministic way to take denoising steps |
| Guidance | Pushing the denoising towards the text prompt |
| Latent | The compressed picture representation inside Stable Diffusion |
| VAE | Compressor/decompressor between pixels and latents |
| CLIP | A model that puts pictures and sentences in the same space |
| VGG-19 | A classification network whose features are used as image descriptors |
| Gram matrix | Which features occur together; a texture summary |
| Sobel filter | Edge detector based on image gradients |
| Strength (SDEdit) | Fraction of noise added to the photo; 0 keeps it, 1 forgets it |
| Bootstrap | Resampling the data to get an uncertainty range |
| Held-out | Data not used for training or tuning |
