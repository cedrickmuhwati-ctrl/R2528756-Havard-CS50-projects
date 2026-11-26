# Traffic Sign Classification

## Final model
- Input: 30x30 RGB images (resized with OpenCV)
- Conv2D (32 filters, 3x3, ReLU) -> MaxPooling2D (2x2)
- Conv2D (64 filters, 3x3, ReLU) -> MaxPooling2D (2x2)
- Flatten -> Dense (128, ReLU) -> Dropout (0.5)
- Dense (43, softmax)
- Adam optimizer, categorical cross-entropy loss, 10 epochs, 40% held out for testing

## Results
Training accuracy rose from about 32% in epoch 1 to about 93% in epoch 10, with training loss falling from 2.86 to 0.23. On the 40% test split the model reached 98.0% accuracy (loss 0.082).

Test accuracy was higher than final training accuracy. This is expected because dropout is active only during training, and the training figure is averaged over the whole epoch while the weights are still improving. The model was still improving at epoch 10, so more epochs might help.

## Experimentation
My first and final architecture (two Conv2D/MaxPooling2D stages, a 128-unit dense layer, and dropout of 0.5) reached 98.0% test accuracy after 10 epochs, and I did not test other configurations.My first and final architecture (two Conv2D/MaxPooling2D stages, a 128-unit dense layer, and dropout of 0.5) reached 98.0% test accuracy after 10 epochs, and I did not test other configurations.

## Observations
Two convolution/pooling stages were enough to learn features that separate the 43 sign classes. Dropout after the hidden layer keeps the dense layer from memorizing the training set.
