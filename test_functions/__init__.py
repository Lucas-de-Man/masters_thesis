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
    'lsq': LSQ,
    #'lsq-shift': LSQShift,
    'sim': Simionescu,
    #'sim-shift': SimonescuShift,
    'tow': Townsend,
    #'tow-shift': TownsendShift,

    # real-world

    # 2D
    '3bar': ThreeBarTrussDesign,

    # 3D
    'ten': TensionCompressionString,

    # 4D
    'beam': WeldedBeamDesign,
    #'ves': VesselDesign,
    #'gas': GasTransmisionCompressor,

    # 7D
    #'spe': SpeedReducerDesign,

    # 9D
    #'pla': PlanetaryGearTrain,

    # 10D
    'rol': RollingElementBearing,

    # 30D
    'cbeam': CantileverBeamDesign,
}