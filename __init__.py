from . import (
    properties,
    operators,
    ui,
)

# Registration order: Model (properties) -> Controller (operators) -> View (ui)
_modules = (
    properties,
    operators,
    ui,
)


def register():
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
