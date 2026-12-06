"""ESP-DTI-Eval: independent computational evaluation + ranking (M7).

Chemical validity gate -> geometry/strain + PoseBusters -> BLIP signal (with OOD
guard) -> validated docking (Vina) -> ADMET estimates -> synthetic accessibility
-> optional OpenMM. Hard rejection filters kept separate from soft Pareto
objectives; diversity-preserving selection.
"""
