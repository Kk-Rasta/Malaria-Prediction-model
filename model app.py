{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "311634c0-8ebb-4377-a984-44a3c40b1fc2",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.\n"
     ]
    }
   ],
   "source": [
    "import numpy as np\n",
    "from tensorflow.keras.models import load_model\n",
    "model = load_model(\"malaria_model.keras\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "f7c3db63-0f4b-43b5-9db5-e3fe380902ef",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m1/1\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 574ms/step\n"
     ]
    },
    {
     "data": {
      "text/plain": [
       "array([[5.20884e+06]], dtype=float32)"
      ]
     },
     "execution_count": 2,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "input_data=np.array([5697183.5, 5516188.5, 5464440.5]).reshape(1,3,1)\n",
    "model.predict(input_data)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "75323935-7e3b-4384-8f5e-71f53a0d1ca5",
   "metadata": {},
   "outputs": [],
   "source": [
    "import streamlit as st"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "0d817ee7-6c73-427c-892c-dd6454965b87",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Overwriting model.py\n"
     ]
    }
   ],
   "source": [
    "%%writefile model.py\n",
    "import numpy as np\n",
    "from tensorflow.keras.models import load_model\n",
    "model = load_model(\"malaria_model.keras\")\n",
    "import streamlit as st\n",
    "st.title('Prediction model by NEXGEN')\n",
    "value1= st.number_input('First malaria value: ')\n",
    "value2= st.number_input('Second malaria value: ')\n",
    "value3= st.number_input('Third malaria value: ')\n",
    "\n",
    "if st.button('Predict '):\n",
    "   input_data=np.array([value1, value2, value3]).reshape(1,3,1)\n",
    "\n",
    "\n",
    "prediction=model.predict(input_data)\n",
    "\n",
    "print('Predicted malaria value: ',prediction[0][0])\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "dbd27162-da83-4f71-97a1-c56667d184e0",
   "metadata": {},
   "outputs": [],
   "source": [
    "!streamlit run model.py"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "85ad0d76-ecaf-4910-a709-d5d2d9facadc",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:tf311]",
   "language": "python",
   "name": "conda-env-tf311-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11.15"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
