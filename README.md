Setup Instructions

Clone the repository.
```git clone https://github.com/Alec1234567/Wildfire-RL```

Create virtual environment, either using IDE tools or on Windows:
```
py -m venv venv
./venv\Scripts\Activate
```
Install requirements with pip
```pip install -r requirements.txt```

If you have made new pip installations, update the requirements with 
```pip freeze > requirements.txt```

Instructions as of Nov 6, 2025:

The main simulation environment is in WIldfireEnvAccelerated.py. This is a sped up version of the original environment.

In the current configuration with the current parameters, it is set to start a single fire in a random location on the map at the beginning of the episode, run the simulation for 100 steps, and then allow the agent to start putting out fires. The reward is simply for the number of fires put out.

resnet_training_demo.ipynb is the most recent training script. This did not train a useful model yet. Try to get that file running and then substitute in a different model.

To view training progress, install tensorboard and then run `tensorboard --logdir ./logs/`. This will return a localhost url, where you can visualize the contents of logs/ including episode length, episode mean reward, and training speed.