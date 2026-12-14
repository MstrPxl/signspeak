# Converting the Keras model for the browser

The trained Keras model (`arsl_all_letters.h5`) was converted to the TensorFlow.js
layers format in Google Colab, where the converter's dependencies install cleanly.

```python
# Cell 1
!pip install "tensorflowjs[tf]==4.21.0" --upgrade --force-reinstall

# Cell 2
import tensorflow as tf
import tensorflowjs as tfjs

print("TF version:", tf.__version__)
print("TFJS version:", tfjs.__version__)

# Cell 3
!tensorflowjs_converter \
  --input_format=keras \
  --output_format=tfjs_layers_model \
  /content/arsl_all_letters.h5 \
  /content/arsl_all_letters.tfjs

# Cell 4
!zip -r arsl_all_letters.tfjs.zip /content/arsl_all_letters.tfjs
```

The output is `model.json` and one weights file. Both go in `model/` at the root of
this repository, where `app.js` loads them.

The order of the 28 outputs is the alphabetical order of the ASCII folder names used
in `02_build_landmarks_dataset.py` (`ain`, `alef`, `ba`, ...). The `labelMap` array
in `app.js` must list the Arabic letters in that same order.
