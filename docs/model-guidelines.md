# Model Guidelines

To support seamless submissions through the SAI client, models should follow a few simple structural conventions. These don’t affect how you train your model, but they ensure the platform can properly save, load, and run it. While you're free to design the internals however you'd like, following the structure below is highly recommended.

Through the SAI CLI, you can create a template in a few simple steps for any of the frameworks defined below!

If you followed the model guidelines to create your model, then saving a model is easy.

## Model Structure

### PyTorch Compatibility Notes

* Class must inherit from `nn.Module`
* Must have a `forward` method, which performs inference given the model input

```python
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # Create the network however you like
        # You can use nn.ModuleList, nn.Sequential, etc

    def forward(self, x):
        # Forward pass through the network
        # Return the output of the forward pass
        return output
```

## Model Saving

```python
# To save in the framework's native format
sai.save_model("Model Name", model)

# To save the model as ONNX
sai.save_model("Model Name", model, use_onnx=True)
```

## Input Preprocessing

### Customize how your model sees the environment state before inference

By default, if you submit a model without specifying a `Preprocessor`, the SAI platform will use the default state returned from the environment as the input for your model. However, you can modify the state with a custom **preprocessor class**, allowing more bespoke models (e.g., RNNs or goal-conditioned models).

Preprocessor classes have access to numpy as `np` and the environment as `env`. No other imports or external variables are allowed.

### Example: Goal-Conditioned State

Below is an example of a custom preprocessor which fetches a goal and appends it to the observation:

```python
class Preprocessor():
    def __init__(self):
        # Initialize with appropriate attributes
        pass

    def get_goal(self):
        # Method to get the current goal
        pass

    def modify_state(self, obs):
        # Append the goal to the observation
        return np.hstack((
            np.expand_dims(obs, axis=0), 
            np.expand_dims(self.get_goal(), axis=0)
        ))
```

### Submitting with a Preprocessor

To use a custom preprocessor with your model submission, you can add it with the `preprocessor_class` keyword argument.

```python
sai.submit(
    "my-model",
    model,
    preprocessor_class=Preprocessor
)
```

Without using a keyword argument, then the `preprocessor_class` must be the fourth argument in the function.

## Action Functions

### Customize how your agent selects actions at each time step

By default, if you submit a model without specifying an action function, the SAI platform will use the following:

* **Discrete Actions**: Assumes the output is *softmax* and then selects using `argmax`.
* **Continuous Actions**: Assumes the output is *tanh* and then rescales it based on the action space definition.

However, you can customize this behavior by creating and submitting your own **action function**, allowing more advanced or probabilistic strategies (e.g., sampling from a policy distribution).

Action functions have access to numpy as `np` and the environment as `env`. No other imports or external variables are allowed.

### Example: Probabilistic Sampling

Below is an example of a custom action function that samples from a policy's softmax output:

```python
def action_function(policy):
    return np.array(
        [np.random.choice(policy.shape[1], p=policy[i]) for i in range(policy.shape[0])]
    )
```

### Submitting with an Action Function

To use a custom action function with your model submission, you can add it as the third argument:

```python
sai.submit(
    "my-model",
    model,
    action_function
)
```