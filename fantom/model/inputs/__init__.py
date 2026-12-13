from .selection_sum import SelectionSumInput
from .summed import SummedInput
from .tft import TFTInput
from .concatenated import ConcatenatedInput

INPUT_MODULES = {"summed": SummedInput, "concatenated": ConcatenatedInput, "selection_sum": SelectionSumInput,
                 "tft": TFTInput}
