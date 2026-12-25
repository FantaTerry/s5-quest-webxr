"""Optional station settings. No stage information, goal or load state."""
from .feasible import station
from s5_carry.bridge import make_controller

def options(cell,preset):
    if cell.mode in ('press','spread'):return dict(level=False,auto=False)
    cfg=station(cell)
    if cell.mode=='squeeze':
        return dict(level=False)
    if preset in ('Bfloor','Bband','Bbias'):cfg['level_floor']=True
    if preset in ('B*','C*','Bfloor','Bband','Bbias'):
        # Equal-height flanges on known deck, fore-aft tool convention.
        cfg.update(level=True,seat_z=cell.deck+.5*cfg['size'][2]+cfg['midpoint'][2])
        if preset in ('Bband','Bbias'):
            # 3 mm nominal transit clearance plus 1 mm for nominal vertical
            # compliance. Bbias perturbs only the transit plane for diagnosis.
            cfg['min_transit_z']=cfg['seat_z']+.004-(.002 if preset=='Bbias' else 0.)
        roof=next((f for f in cfg['fixtures'] if f['name']=='rack_roof'),None)
        if roof is not None:
            cfg.update(oriented=True,ceiling=roof['center'][2]-.5*roof['size'][2]
                       -.5*cfg['size'][2]+cfg['midpoint'][2]-.0015)
    return cfg

def install(trial,preset=None):
    """Call just after Trial creation (and after resets), before taking control."""
    tag=preset or trial.method
    if tag not in ('A','B','C','B*','C*','Bfloor','Bband','Bbias') or tag[0]!=trial.method:
        raise ValueError((trial.method,tag))
    ctrl=make_controller(trial.method,options(trial.cell,tag))
    ctrl.reset(trial.observe())
    trial.controller=ctrl
    return ctrl
