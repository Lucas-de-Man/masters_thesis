from .townsend import *
from .lsq import *
from .tension_compression_string import *
from .cantilever_beam_design import *
from .rolling_element_bearing import *
from .simionescu import *
from .three_bar_truss_design import *
from .welded_beam_design import *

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
    #'ves': VesselDesign,
    #'gas': GasTransmisionCompressor,

    # 7D
    #'spe': SpeedReducerDesign,

    # 9D
    #'pla': PlanetaryGearTrain,

    # 10D
    'Rolling_Element_Bearing_Design': RollingElementBearing,

    # 30D
    'Cantilever_Beam_Design': CantileverBeamDesign
}