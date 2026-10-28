"""Actuator system identification: excitation signals, recording, frequency
response and fitting of the servo model used in simulation."""
from .analysis import FrequencyResponse, fit_model, frequency_response, step_metrics
from .model import ServoModel
from .recording import Recording, record
from .signals import SIGNALS, generate

__all__ = ["SIGNALS", "generate", "ServoModel", "Recording", "record", "FrequencyResponse",
           "frequency_response", "fit_model", "step_metrics"]
