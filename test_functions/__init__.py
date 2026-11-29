from .townsend import *
from .lsq import *
from .tension_compression_string import *
from .cantilever_beam_design import *
from .rolling_element_bearing import *
from .simionescu import *
from .three_bar_truss_design import *
from .welded_beam_design import *
from .pressure_vessel_design import *
from .gas_transmision_compressor import *
from .speed_reducer_design import *
from .planetary_gear_train import *

test_functions = {

    # synthetic

    # 2D
    'LSQ_Function': LSQ,
    #'lsq-shift': LSQShift,
    'Simionescu_Function': Simionescu,
    #'sim-shift': SimonescuShift,
    'Townsend_Function': Townsend,
    #'tow-shift': TownsendShift,

    # real-world

    # 2D
    'Three_Bar_Truss_Design': ThreeBarTrussDesign,

    # 3D
    'Tension_Compression_String_Design': TensionCompressionString,

    # 4D
    'Welded_Beam_Design': WeldedBeamDesign,
    'Pressure_Vessel_Design': PressureVesselDesign,
    'Gas_Transmission_Compressor_Design': GasTransmisionCompressor,

    # 7D
    'Speed_Reducer_Design': SpeedReducerDesign,

    # 9D
    'Planetary_Gear_Train': PlanetaryGearTrain,

    # 10D
    'Rolling_Element_Bearing_Design': RollingElementBearing,

    # 30D
    'Cantilever_Beam_Design': CantileverBeamDesign
}