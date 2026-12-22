import random
import numpy as np

from common.designcfgs import get_design_boot_addr
from common.spike import SPIKE_STARTADDR
from params.fuzzparams import (
    LIMIT_MEM_SATURATION_RATIO,
    MAX_NUM_FENCES_PER_EXECUTION,
    RELOCATOR_REGISTER_ID,
    FPU_ENDIS_REGISTER_ID,
    MPP_BOTH_ENDIS_REGISTER_ID,
    MPP_TOP_ENDIS_REGISTER_ID,
    SPP_ENDIS_REGISTER_ID,
)
from rv.asmutil import li_into_reg, to_unsigned
from rv.csrids import CSR_IDS
from cascade.fuzzerstate import FuzzerState
from cascade.memview import MemoryView
from cascade.initialblock import gen_initial_basic_block
from cascade.finalblock import finalblock
from cascade.basicblock import (
    gen_basicblock,
    gen_random_data_block,
    alloc_final_basic_block,
    alloc_context_saver_bb,
    pop_last_bbs_to_connect_with_final_block,
    gen_memop_addrs,
    gen_producer_id_to_tgtaddr,
)
from cascade.blacklist import (
    blacklist_changing_instructions,
    blacklist_final_block,
    blacklist_context_setter,
)
from cascade.cfinstructionclasses import (
    is_placeholder,
    PlaceholderProducerInstr0,
    PlaceholderProducerInstr1,
    PlaceholderPreConsumerInstr,
    PlaceholderConsumerInstr,
    R12DInstruction,
    RegImmInstruction,
    ImmRdInstruction,
    JALInstruction,
    JALRInstruction,
    SpecialInstruction,
    IntLoadInstruction,
    IntStoreInstruction,
    FloatLoadInstruction,
    FloatStoreInstruction,
    FloatToIntInstruction,
    IntToFloatInstruction,
    Float4Instruction,
    Float3Instruction,
    Float3NoRmInstruction,
    Float2Instruction,
    FloatIntRd2Instruction,
    FloatIntRd1Instruction,
    CSRRegInstruction,
    CSRImmInstruction,
    ExceptionInstruction,
    MisalignedMemInstruction,
    TvecWriterInstruction,
    EPCWriterInstruction,
    GenericCSRWriterInstruction,
    PrivilegeDescentInstruction,
)
from cascade.privilegestate import PrivilegeStateEnum
from cascade.toleratebugs import (
    is_tolerate_kronos_fence,
    is_tolerate_picorv32_fence,
    is_forbid_vexriscv_csrs,
)
from cascade.util import (
    ISAInstrClass,
    IntRegIndivState,
    BASIC_BLOCK_MIN_SPACE,
    INSTRUCTIONS_BY_ISA_CLASS,
)
from cascade.spikeresolution import spike_resolution
from cascade.genelf import gen_elf_from_bbs
from cascade.randomize.pickisainstrclass import ISAINSTRCLASS_INITIAL_BOOSTERS
from cascade.randomize.pickexceptionop import EXCEPTION_OP_TYPE_INITIAL_BOOSTERS
from cascade.randomize.pickmemop import is_instrstr_load, get_alignment_bits

INT64_EDGES = [
    0x0000000000000000,
    0x0000000000000001,
    0x0000000000000002,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFE,
    0x000000007FFFFFFF,
    0x0000000080000000,
    0x00000000FFFFFFFF,
    0xFFFFFFFF80000000,
    0xFFFFFFFF7FFFFFFF,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0x5555555555555555,
    0xAAAAAAAAAAAAAAAA,
]
for _b in range(1, 63, 3):
    INT64_EDGES.append(1 << _b)
    INT64_EDGES.append((-(1 << _b)) & 0xFFFFFFFFFFFFFFFF)

FP64_EDGES = [
    0xFFFFFFFF00000000,
    0xFFFFFFFF80000000,
    0xFFFFFFFF3F800000,
    0xFFFFFFFFBF800000,
    0xFFFFFFFF00000001,
    0xFFFFFFFF80000001,
    0xFFFFFFFF007FFFFF,
    0xFFFFFFFF7F7FFFFF,
    0xFFFFFFFFFF7FFFFF,
    0xFFFFFFFF7F800000,
    0xFFFFFFFFFF800000,
    0xFFFFFFFF7FC00000,
    0xFFFFFFFF7F800001,
    0xFFFFFFFFFF800001,
    0x0000000000000000,
    0x8000000000000000,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x0000000000000001,
    0x8000000000000001,
    0x000FFFFFFFFFFFFF,
    0x7FEFFFFFFFFFFFFF,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000000,
    0x7FF0000000000001,
]
for _k in range(0, 52, 2):
    FP64_EDGES.append(0x3FF0000000000000 | (1 << _k))
    FP64_EDGES.append(0xBFF0000000000000 | (1 << _k))
for _k in range(0, 23, 2):
    FP64_EDGES.append(0xFFFFFFFF3F800000 | (1 << _k))
    FP64_EDGES.append(0xFFFFFFFFBF800000 | (1 << _k))

FP32_EDGES = [x & 0xFFFFFFFF for x in FP64_EDGES[:14]] + [(0x3F800000 | (1 << _k)) for _k in range(0, 23, 2)]

IMM12_EDGES = [-2048, -1024, -256, -2, -1, 0, 1, 2, 15, 16, 31, 63, 127, 255, 1024, 2047]
RM_CHOICES = (0, 1, 2, 3, 4, 7)
CSR_REG_OPS = ("csrrw", "csrrs", "csrrc")
CSR_IMM_OPS = ("csrrwi", "csrrsi", "csrrci")


def _refresh_pick_weights(fstate):
    fstate.fpuweight = 0.65 + 0.35 * random.random()
    for cls in ISAInstrClass:
        mult = fstate.fpuweight if cls in (
            ISAInstrClass.MEMFPU, ISAInstrClass.FPU, ISAInstrClass.FPU64,
            ISAInstrClass.MEMFPUD, ISAInstrClass.FPUD, ISAInstrClass.FPUD64,
        ) else 1.0
        fstate.isapickweights[cls] = (random.random() + 0.05) * ISAINSTRCLASS_INITIAL_BOOSTERS[cls] * mult
    for exc_k in list(fstate.exceptionoppickweights.keys()):
        fstate.exceptionoppickweights[exc_k] = (random.random() + 0.05) * EXCEPTION_OP_TYPE_INITIAL_BOOSTERS[exc_k]
    if fstate.design_has_fpu:
        fstate.proba_change_rm = random.random()
    fstate.proba_ebreak_instead_of_ecall = random.random()


def _can_emit_fence(fstate):
    if "kronos" in fstate.design_name and not is_tolerate_kronos_fence():
        return False
    if "picorv32" in fstate.design_name and not is_tolerate_picorv32_fence():
        return False
    if MAX_NUM_FENCES_PER_EXECUTION is not None and fstate.special_instrs_count >= MAX_NUM_FENCES_PER_EXECUTION:
        return False
    return True


def _allowed_r12d_ops(fstate):
    ops = ["add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and"]
    if fstate.is_design_64bit:
        ops += ["addw", "subw", "sllw", "srlw", "sraw"]
    if fstate.design_has_muldiv:
        ops += ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"]
        if fstate.is_design_64bit:
            ops += ["mulw", "divw", "divuw", "remw", "remuw"]
    return ops


def _stall_r12d_ops(fstate):
    if fstate.design_has_muldiv:
        ops = ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"]
        if fstate.is_design_64bit:
            ops += ["mulw", "divw", "divuw", "remw", "remuw"]
        return ops
    return _allowed_r12d_ops(fstate)


def _step_reg_and_env_state(ins, reg_state, priv_info, fstate):
    if isinstance(ins, PlaceholderProducerInstr0):
        reg_state[ins.rd] = IntRegIndivState.PRODUCED0
    elif isinstance(ins, PlaceholderProducerInstr1):
        reg_state[ins.rd] = IntRegIndivState.PRODUCED1
    elif isinstance(ins, PlaceholderConsumerInstr):
        reg_state[ins.rd] = IntRegIndivState.CONSUMED
    elif isinstance(ins, (JALRInstruction, IntLoadInstruction, IntStoreInstruction, FloatLoadInstruction, FloatStoreInstruction)):
        if 0 < ins.rs1 < fstate.num_pickable_regs:
            reg_state[ins.rs1] = IntRegIndivState.FREE
    elif isinstance(ins, MisalignedMemInstruction):
        rs1 = ins.meminstr.rs1
        if 0 < rs1 < fstate.num_pickable_regs:
            reg_state[rs1] = IntRegIndivState.FREE
    elif isinstance(ins, (TvecWriterInstruction, EPCWriterInstruction, GenericCSRWriterInstruction)):
        rs1 = ins.csr_instr.rs1
        if 0 < rs1 < fstate.num_pickable_regs:
            reg_state[rs1] = IntRegIndivState.FREE

    if isinstance(ins, CSRRegInstruction) and ins.csr_id == CSR_IDS.MSTATUS:
        if ins.rs1 == FPU_ENDIS_REGISTER_ID:
            if ins.instr_str == "csrrc":
                priv_info["fpu_on"] = False
            elif ins.instr_str in ("csrrs", "csrrw"):
                priv_info["fpu_on"] = True
        elif ins.rs1 == MPP_BOTH_ENDIS_REGISTER_ID:
            if ins.instr_str == "csrrc":
                priv_info["mpp"] = PrivilegeStateEnum.USER
            elif ins.instr_str == "csrrs":
                priv_info["mpp"] = PrivilegeStateEnum.MACHINE
        elif ins.rs1 == MPP_TOP_ENDIS_REGISTER_ID and ins.instr_str == "csrrc":
            priv_info["mpp"] = PrivilegeStateEnum.SUPERVISOR
        elif ins.rs1 == SPP_ENDIS_REGISTER_ID:
            if ins.instr_str == "csrrc":
                priv_info["spp"] = PrivilegeStateEnum.USER
            elif ins.instr_str == "csrrs":
                priv_info["spp"] = PrivilegeStateEnum.SUPERVISOR
    elif isinstance(ins, PrivilegeDescentInstruction):
        if ins.is_mret:
            priv_info["priv"] = priv_info["mpp"]
            priv_info["mpp"] = PrivilegeStateEnum.USER
        else:
            priv_info["priv"] = priv_info["spp"]
            priv_info["spp"] = PrivilegeStateEnum.USER
    elif isinstance(ins, ExceptionInstruction):
        old_p = priv_info["priv"]
        if ins.is_mtvec:
            priv_info["mpp"] = old_p
            priv_info["priv"] = PrivilegeStateEnum.MACHINE
        else:
            priv_info["spp"] = old_p
            priv_info["priv"] = PrivilegeStateEnum.SUPERVISOR


def _mutate_data_arrays(fstate, rng, rate=0.55):
    n_int = fstate.num_pickable_regs - 1
    n_tot = len(fstate.initial_reg_data_content)
    for i in range(n_tot):
        if rng.random() > rate:
            continue
        if i < n_int:
            val = INT64_EDGES[rng.randrange(len(INT64_EDGES))]
            fstate.initial_reg_data_content[i] = val & 0xFFFFFFFFFFFFFFFF
        else:
            pool = FP64_EDGES if (fstate.design_has_fpud or fstate.is_design_64bit) else FP32_EDGES
            fstate.initial_reg_data_content[i] = pool[rng.randrange(len(pool))] & 0xFFFFFFFFFFFFFFFF

    n_rb = len(fstate.random_block_content4by4bytes)
    for _ in range(min(n_rb, 24)):
        idx = rng.randrange(n_rb)
        fstate.random_block_content4by4bytes[idx] = INT64_EDGES[rng.randrange(len(INT64_EDGES))] & 0xFFFFFFFF


def _splice_stress_blocks(fstate, rng):
    is_vex = "vexriscv" in fstate.design_name
    can_csr = fstate.design_name != "picorv32" and not (is_vex and is_forbid_vexriscv_csrs())
    n_regs = fstate.num_pickable_regs
    n_fregs = fstate.num_pickable_floating_regs

    reg_state = [IntRegIndivState.FREE for _ in range(n_regs)]
    priv_info = {
        "priv": PrivilegeStateEnum.MACHINE,
        "mpp": PrivilegeStateEnum.MACHINE,
        "spp": PrivilegeStateEnum.SUPERVISOR,
        "fpu_on": bool(fstate.design_has_fpu),
    }

    candidates = []
    free_at_0 = [r for r in range(1, n_regs)]
    if len(free_at_0) >= 3:
        candidates.append((0, list(free_at_0), dict(priv_info)))

    for bb_id in range(1, len(fstate.instr_objs_seq) - 1):
        for ins in fstate.instr_objs_seq[bb_id]:
            _step_reg_and_env_state(ins, reg_state, priv_info, fstate)
        last_ins = fstate.instr_objs_seq[bb_id][-1]
        free_nz = [r for r in range(1, n_regs) if reg_state[r] == IntRegIndivState.FREE]
        if len(free_nz) >= 3 and isinstance(last_ins, (JALInstruction, JALRInstruction, PrivilegeDescentInstruction)):
            candidates.append((bb_id, free_nz, dict(priv_info)))

    if not candidates:
        return

    chosen = [candidates[0]]
    non_m = [c for c in candidates[1:] if c[2]["priv"] != PrivilegeStateEnum.MACHINE]
    if non_m and rng.random() < 0.75:
        chosen.append(rng.choice(non_m))
    elif len(candidates) > 1 and rng.random() < 0.55:
        chosen.append(rng.choice(candidates[1:]))

    chosen.sort(key=lambda x: x[0], reverse=True)

    for k_idx, free_nz, pinfo in chosen:
        r1, r2, r3 = free_nz[0], free_nz[1], free_nz[2]
        priv = pinfo["priv"]
        fpu_on = pinfo["fpu_on"]
        seq = []

        if priv == PrivilegeStateEnum.MACHINE and can_csr:
            m_ro = [CSR_IDS.MISA, CSR_IDS.MVENDORID, CSR_IDS.MARCHID, CSR_IDS.MIMPID, CSR_IDS.MHARTID, CSR_IDS.MSTATUS]
            for cid in rng.sample(m_ro, k=min(3, len(m_ro))):
                seq.append(CSRImmInstruction(rng.choice(("csrrsi", "csrrci")), 0, 0, cid))

            m_rw = [CSR_IDS.MTVAL, CSR_IDS.MSCRATCH, CSR_IDS.MCAUSE, CSR_IDS.MCYCLE]
            for cid in rng.sample(m_rw, k=min(3, len(m_rw))):
                seq.append(CSRImmInstruction(rng.choice(CSR_IMM_OPS), 0, rng.choice([0, 1, 7, 15]), cid))
                if cid in (CSR_IDS.MSCRATCH, CSR_IDS.MTVAL):
                    seq.append(CSRRegInstruction(rng.choice(CSR_REG_OPS), 0, rng.choice([0, r1]), cid))

            if fstate.design_has_pmp and rng.random() < 0.75:
                for p_csr in rng.sample([CSR_IDS.PMPADDR1, CSR_IDS.PMPADDR2, CSR_IDS.PMPADDR3], k=2):
                    seq.append(CSRRegInstruction(rng.choice(CSR_REG_OPS), 0, rng.choice([0, r1, r2]), p_csr))

            if fstate.design_has_supervisor_mode:
                s_csrs = [CSR_IDS.SSTATUS, CSR_IDS.SIP, CSR_IDS.STVAL, CSR_IDS.SSCRATCH, CSR_IDS.SCAUSE, CSR_IDS.SCOUNTEREN, CSR_IDS.MCOUNTEREN]
                for cid in rng.sample(s_csrs, k=4):
                    if cid in (CSR_IDS.SSTATUS, CSR_IDS.SIP):
                        seq.append(CSRImmInstruction("csrrsi", 0, 0, cid))
                    else:
                        seq.append(CSRImmInstruction(rng.choice(CSR_IMM_OPS), 0, rng.choice([0, 1, 5, 15]), cid))
                if k_idx == 0:
                    for icid in (CSR_IDS.MIE, CSR_IDS.SIE, CSR_IDS.MIDELEG):
                        seq.append(CSRImmInstruction("csrrsi", 0, 7, icid))
                        seq.append(CSRImmInstruction("csrrwi", 0, 0, icid))
                seq.append(CSRRegInstruction("csrrw", 0, 0, CSR_IDS.SATP))

            if fstate.is_design_64bit:
                hpm_csrs = [CSR_IDS.MHPMEVENT3, CSR_IDS.MHPMEVENT4, CSR_IDS.MHPMEVENT31, CSR_IDS.MHPMCOUNTER3, CSR_IDS.MHPMCOUNTER4]
                for cid in rng.sample(hpm_csrs, k=3):
                    seq.append(CSRImmInstruction(rng.choice(CSR_IMM_OPS), 0, rng.choice([0, 1, 3, 15]), cid))

            if fstate.design_has_supervisor_mode and fstate.design_has_user_mode and rng.random() < 0.70:
                rd_addr = fstate.random_data_block_start_addr
                lui_imm, addi_imm = li_into_reg(to_unsigned(rd_addr, fstate.is_design_64bit), False)
                seq.append(ImmRdInstruction("lui", r2, lui_imm, fstate.is_design_64bit, is_rd_nonpickable_ok=True))
                seq.append(RegImmInstruction("addi", r2, r2, addi_imm, fstate.is_design_64bit, is_rd_nonpickable_ok=True))
                seq.append(R12DInstruction("add", r2, r2, RELOCATOR_REGISTER_ID))
                seq.append(CSRRegInstruction("csrrc", 0, MPP_BOTH_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                seq.append(ImmRdInstruction("lui", r1, 0xE0, fstate.is_design_64bit))
                seq.append(CSRRegInstruction("csrrs", 0, r1, CSR_IDS.MSTATUS))
                seq.append(IntLoadInstruction("lw", r3, r2, 0, -1, fstate.is_design_64bit))
                seq.append(IntLoadInstruction("lbu", r3, r2, 1, -1, fstate.is_design_64bit))
                seq.append(CSRRegInstruction("csrrs", 0, MPP_BOTH_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                seq.append(CSRRegInstruction("csrrc", 0, MPP_TOP_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                seq.append(IntLoadInstruction("lh", r3, r2, 2, -1, fstate.is_design_64bit))
                seq.append(ImmRdInstruction("lui", r1, 0x20, fstate.is_design_64bit))
                seq.append(CSRRegInstruction("csrrc", 0, r1, CSR_IDS.MSTATUS))
                orig_mpp = pinfo["mpp"]
                if orig_mpp == PrivilegeStateEnum.USER:
                    seq.append(CSRRegInstruction("csrrc", 0, MPP_BOTH_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                elif orig_mpp == PrivilegeStateEnum.SUPERVISOR:
                    seq.append(CSRRegInstruction("csrrs", 0, MPP_BOTH_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                    seq.append(CSRRegInstruction("csrrc", 0, MPP_TOP_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))
                else:
                    seq.append(CSRRegInstruction("csrrs", 0, MPP_BOTH_ENDIS_REGISTER_ID, CSR_IDS.MSTATUS))

        elif priv == PrivilegeStateEnum.SUPERVISOR and can_csr and fstate.design_has_supervisor_mode:
            for cid in [CSR_IDS.SSTATUS, CSR_IDS.STVAL, CSR_IDS.SSCRATCH, CSR_IDS.SCAUSE, CSR_IDS.SATP]:
                if cid == CSR_IDS.SSTATUS:
                    seq.append(CSRImmInstruction("csrrsi", 0, 0, cid))
                elif cid == CSR_IDS.SATP:
                    seq.append(CSRRegInstruction("csrrw", 0, 0, cid))
                else:
                    seq.append(CSRImmInstruction(rng.choice(CSR_IMM_OPS), 0, rng.choice([0, 1, 7, 15]), cid))

        if fpu_on and fstate.design_has_fpu and n_fregs >= 1:
            seq.append(CSRImmInstruction(rng.choice(CSR_IMM_OPS), 0, rng.choice([0, 1, 15, 31]), CSR_IDS.FFLAGS))
            seq.append(CSRImmInstruction("csrrwi", 0, rng.choice([0, 1, 2, 3, 4]), CSR_IDS.FRM))
            fa = rng.randrange(n_fregs)
            fb = rng.randrange(n_fregs)
            fd = rng.randrange(n_fregs)
            rm = rng.choice(RM_CHOICES)
            is_d = fstate.design_has_fpud and rng.random() < 0.65
            if not is_vex:
                k_sh = rng.randrange(1, 51 if is_d else 22)
                seq.append(RegImmInstruction("addi", r1, 0, 1, fstate.is_design_64bit))
                seq.append(RegImmInstruction("slli", r2, r1, k_sh, fstate.is_design_64bit))
                seq.append(RegImmInstruction("addi", r2, r2, 1, fstate.is_design_64bit))
                cvt_op = ("fcvt.d.l" if fstate.is_design_64bit else "fcvt.d.w") if is_d else "fcvt.s.w"
                seq.append(IntToFloatInstruction(cvt_op, fa, r2, rm, fstate.is_design_64bit))
                seq.append(RegImmInstruction("slli", r3, r1, k_sh, fstate.is_design_64bit))
                seq.append(IntToFloatInstruction(cvt_op, fb, r3, rm, fstate.is_design_64bit))
                seq.append(ImmRdInstruction("lui", r1, 0, fstate.is_design_64bit))
                seq.append(RegImmInstruction("addi", r1, 0, 1, fstate.is_design_64bit))
                seq.append(IntToFloatInstruction(cvt_op, fd, r1, rm, fstate.is_design_64bit))
                seq.append(Float4Instruction("fmsub.d" if is_d else "fmsub.s", fd, fa, fd, fb, rm, fstate.is_design_64bit))
            seq.append(Float3Instruction("fdiv.d" if is_d else "fdiv.s", fd, fa, fb, rm, fstate.is_design_64bit))
            seq.append(Float2Instruction("fsqrt.d" if is_d else "fsqrt.s", fa, fb, rm, fstate.is_design_64bit))
            seq.append(FloatIntRd1Instruction("fclass.d" if is_d else "fclass.s", r3, fd, fstate.is_design_64bit))

        if fstate.design_has_muldiv and rng.random() < 0.80:
            sh = rng.randrange(1, 63 if fstate.is_design_64bit else 31)
            seq.append(RegImmInstruction("addi", r1, 0, -1, fstate.is_design_64bit))
            seq.append(RegImmInstruction("addi", r2, 0, 1, fstate.is_design_64bit))
            seq.append(RegImmInstruction("slli", r2, r2, sh, fstate.is_design_64bit))
            seq.append(R12DInstruction(rng.choice(["div", "divu", "rem", "remu", "mulh", "mulhsu"]), r3, r2, r1))
            seq.append(R12DInstruction(rng.choice(["div", "divu", "rem", "remu"]), r3, r2, 0))
            if fstate.is_design_64bit:
                seq.append(ImmRdInstruction("lui", r2, 0x80000, True))
                seq.append(R12DInstruction(rng.choice(["divw", "remw", "divuw", "remuw"]), r3, r2, r1))
                seq.append(R12DInstruction("divw", r3, r2, 0))

        if _can_emit_fence(fstate) and rng.random() < 0.55:
            seq.append(SpecialInstruction("fence.i", 0, 0))
            fstate.special_instrs_count += 1

        if not seq:
            continue

        prev_bb = fstate.instr_objs_seq[k_idx]
        prev_last = prev_bb[-1]
        prev_last_pc = fstate.bb_start_addr_seq[k_idx] + 4 * (len(prev_bb) - 1)
        next_bb_addr = fstate.bb_start_addr_seq[k_idx + 1]
        n_bytes = 4 * (len(seq) + 1)

        lo = max(0, next_bb_addr - (1 << 19) + n_bytes + 64)
        hi = min(fstate.memsize, next_bb_addr + (1 << 19) - n_bytes - 64)
        if isinstance(prev_last, JALInstruction):
            lo = max(lo, prev_last_pc - (1 << 19) + 64)
            hi = min(hi, prev_last_pc + (1 << 19) - 64)
        if hi - lo <= n_bytes + 32:
            continue

        splice_addr = fstate.memview.gen_random_free_addr(2, n_bytes + 16, lo, hi)
        if splice_addr is None:
            continue

        last_pc = splice_addr + 4 * len(seq)
        out_imm = next_bb_addr - last_pc
        if not (-(1 << 19) <= out_imm < (1 << 19)):
            continue
        if isinstance(prev_last, JALInstruction):
            in_imm = splice_addr - prev_last_pc
            if not (-(1 << 19) <= in_imm < (1 << 19)):
                continue
            prev_last.imm = in_imm

        # Allocate spliced block in free memory so existing instruction PCs do not shift
        fstate.memview.alloc_mem_range(splice_addr, splice_addr + n_bytes)
        seq.append(JALInstruction("jal", 0, out_imm))
        fstate.instr_objs_seq.insert(k_idx + 1, seq)
        fstate.bb_start_addr_seq.insert(k_idx + 1, splice_addr)
        if k_idx < len(fstate.saved_reg_states):
            fstate.saved_reg_states.insert(k_idx + 1, fstate.saved_reg_states[k_idx])


def _mutate_ir_hazards(fstate, rng, rate=0.38):
    is_vex = "vexriscv" in fstate.design_name
    n_regs = fstate.num_pickable_regs
    n_fregs = fstate.num_pickable_floating_regs
    r12d_all = _allowed_r12d_ops(fstate)
    r12d_stall = _stall_r12d_ops(fstate)
    load_ops = ["lb", "lh", "lw", "lbu", "lhu"] + (["lwu", "ld"] if fstate.is_design_64bit else [])
    store_ops = ["sb", "sh", "sw"] + (["sd"] if fstate.is_design_64bit else [])
    f3_ops = ["fadd.s", "fsub.s", "fmul.s", "fdiv.s"] + (["fadd.d", "fsub.d", "fmul.d", "fdiv.d"] if fstate.design_has_fpud else [])
    f4_ops = [] if is_vex else (["fmadd.s", "fmsub.s", "fnmsub.s", "fnmadd.s"] + (["fmadd.d", "fmsub.d", "fnmsub.d", "fnmadd.d"] if fstate.design_has_fpud else []))
    if is_vex:
        f3n_ops = ["fmin.s", "fmax.s"] + (["fmin.d", "fmax.d"] if fstate.design_has_fpud else [])
    else:
        f3n_ops = ["fsgnj.s", "fsgnjn.s", "fsgnjx.s", "fmin.s", "fmax.s"] + (["fsgnj.d", "fsgnjn.d", "fsgnjx.d", "fmin.d", "fmax.d"] if fstate.design_has_fpud else [])
    f2_ops = ["fsqrt.s"] + (["fsqrt.d", "fcvt.d.s", "fcvt.s.d"] if fstate.design_has_fpud else [])
    fcmp_ops = ["feq.s", "flt.s", "fle.s"] + (["feq.d", "flt.d", "fle.d"] if fstate.design_has_fpud else [])
    fcls_ops = ["fmv.x.w", "fclass.s"] + (["fclass.d"] if fstate.design_has_fpud else []) + (["fmv.x.d"] if (fstate.design_has_fpud and fstate.is_design_64bit) else [])
    f2i_ops = ["fcvt.w.s", "fcvt.wu.s"] + (["fcvt.l.s", "fcvt.lu.s"] if fstate.is_design_64bit else []) + (["fcvt.w.d", "fcvt.wu.d"] if fstate.design_has_fpud else []) + (["fcvt.l.d", "fcvt.lu.d"] if (fstate.design_has_fpud and fstate.is_design_64bit) else [])
    i2f_ops = ["fcvt.s.w", "fcvt.s.wu"] + (["fcvt.s.l", "fcvt.s.lu"] if fstate.is_design_64bit else []) + (["fcvt.d.w", "fcvt.d.wu"] if fstate.design_has_fpud else []) + (["fcvt.d.l", "fcvt.d.lu"] if (fstate.design_has_fpud and fstate.is_design_64bit) else [])

    reg_state = [IntRegIndivState.FREE for _ in range(n_regs)]
    priv_info = {
        "priv": PrivilegeStateEnum.MACHINE,
        "mpp": PrivilegeStateEnum.MACHINE,
        "spp": PrivilegeStateEnum.SUPERVISOR,
        "fpu_on": bool(fstate.design_has_fpu),
    }

    for bb_id in range(1, len(fstate.instr_objs_seq)):
        bb = fstate.instr_objs_seq[bb_id]
        last_free_rd = 0
        last_frd = 0

        for i in range(len(bb) - 1):
            ins = bb[i]
            nxt = bb[i + 1]
            free_regs = [r for r in range(n_regs) if reg_state[r] == IntRegIndivState.FREE]
            free_nz = [r for r in free_regs if r > 0]
            next_is_csr_or_ph = isinstance(nxt, (CSRRegInstruction, PlaceholderPreConsumerInstr, PlaceholderConsumerInstr))

            if not is_placeholder(ins) and not next_is_csr_or_ph and rng.random() < rate:
                if isinstance(ins, CSRRegInstruction) and ins.csr_id in (CSR_IDS.MSCRATCH, CSR_IDS.SSCRATCH) and ins.rd < n_regs and ins.rs1 < n_regs:
                    if ins.rd in free_regs:
                        ins.instr_str = rng.choice(CSR_REG_OPS)
                        if rng.random() < 0.35:
                            ins.rs1 = 0
                        elif last_free_rd in free_regs and rng.random() < 0.45:
                            ins.rs1 = last_free_rd

                elif isinstance(ins, CSRImmInstruction) and ins.csr_id in (CSR_IDS.MCAUSE, CSR_IDS.SCAUSE, CSR_IDS.MHPMCOUNTER3, CSR_IDS.MHPMEVENT31):
                    if ins.rd == 0 or ins.rd in free_regs:
                        ins.instr_str = rng.choice(CSR_IMM_OPS)
                        ins.uimm = rng.choice([0, 1, 2, 7, 15])

                elif isinstance(ins, R12DInstruction) and ins.rd < n_regs and ins.rs1 < n_regs and ins.rs2 < n_regs:
                    if ins.rd in free_regs:
                        ins.instr_str = rng.choice(r12d_stall if rng.random() < 0.65 else r12d_all)
                        hmode = rng.random()
                        if hmode < 0.35 and last_free_rd in free_regs and last_free_rd > 0:
                            ins.rs1 = last_free_rd
                        elif hmode < 0.60 and free_nz:
                            r_pick = rng.choice(free_nz)
                            ins.rs1 = r_pick
                            ins.rs2 = r_pick
                        elif hmode < 0.78:
                            ins.rs2 = 0
                        if rng.random() < 0.30 and free_nz:
                            ins.rd = rng.choice(free_nz)

                elif isinstance(ins, RegImmInstruction) and ins.rd < n_regs and ins.rs1 < n_regs:
                    if ins.rd in free_regs:
                        if ins.instr_str in ("slli", "srli", "srai"):
                            max_sh = 64 if fstate.is_design_64bit else 32
                            ins.imm = rng.choice([0, 1, 7, 15, 16, 31, max_sh - 1])
                        elif ins.instr_str in ("slliw", "srliw", "sraiw"):
                            ins.imm = rng.choice([0, 1, 7, 15, 16, 31])
                        else:
                            ins.imm = rng.choice(IMM12_EDGES)
                        if last_free_rd in free_regs and last_free_rd > 0 and rng.random() < 0.35:
                            ins.rs1 = last_free_rd

                elif isinstance(ins, ImmRdInstruction) and ins.rd < n_regs and ins.rd in free_regs:
                    ins.imm = rng.choice([0, 1, 0x7FFFF, 0x80000, 0xFFFFF, 0x55555, 0xAAAAA])

                elif isinstance(ins, IntLoadInstruction) and ins.producer_id > 0 and ins.rd < n_regs and ins.rs1 < n_regs:
                    ins.instr_str = rng.choice(load_ops)

                elif isinstance(ins, IntStoreInstruction) and ins.producer_id > 0 and ins.rs1 < n_regs and ins.rs2 < n_regs:
                    ins.instr_str = rng.choice(store_ops)
                    if last_free_rd in free_regs and last_free_rd > 0 and rng.random() < 0.35:
                        ins.rs2 = last_free_rd

                elif priv_info["fpu_on"] and n_fregs > 0:
                    if isinstance(ins, Float3Instruction):
                        ins.instr_str = rng.choice(f3_ops)
                        ins.rm = rng.choice(RM_CHOICES)
                        if rng.random() < 0.40:
                            ins.frs2 = ins.frs1
                        elif rng.random() < 0.40:
                            ins.frs1 = last_frd
                    elif isinstance(ins, Float4Instruction) and f4_ops:
                        ins.instr_str = rng.choice(f4_ops)
                        ins.rm = rng.choice(RM_CHOICES)
                        if rng.random() < 0.55:
                            ins.instr_str = "fmsub.d" if (fstate.design_has_fpud and rng.random() < 0.6) else "fmsub.s"
                            ins.frs3 = ins.frs1
                    elif isinstance(ins, Float3NoRmInstruction) and f3n_ops:
                        ins.instr_str = rng.choice(f3n_ops)
                        if rng.random() < 0.35:
                            ins.frs2 = ins.frs1
                    elif isinstance(ins, Float2Instruction):
                        ins.instr_str = rng.choice(f2_ops)
                        ins.rm = rng.choice(RM_CHOICES)
                    elif isinstance(ins, FloatIntRd2Instruction) and ins.rd in free_regs:
                        ins.instr_str = rng.choice(fcmp_ops)
                        if rng.random() < 0.35:
                            ins.frs2 = ins.frs1
                    elif isinstance(ins, FloatIntRd1Instruction) and ins.rd in free_regs:
                        ins.instr_str = rng.choice(fcls_ops)
                    elif isinstance(ins, FloatToIntInstruction) and ins.rd in free_regs:
                        ins.instr_str = rng.choice(f2i_ops)
                        ins.rm = rng.choice(RM_CHOICES)
                    elif isinstance(ins, IntToFloatInstruction):
                        ins.instr_str = rng.choice(i2f_ops)
                        ins.rm = rng.choice(RM_CHOICES)

                elif isinstance(ins, SpecialInstruction) and _can_emit_fence(fstate):
                    ins.instr_str = "fence.i" if ins.instr_str == "fence" else "fence"

            _step_reg_and_env_state(ins, reg_state, priv_info, fstate)
            if hasattr(ins, "rd") and isinstance(ins.rd, int) and 0 < ins.rd < n_regs and reg_state[ins.rd] == IntRegIndivState.FREE:
                last_free_rd = ins.rd
            if hasattr(ins, "frd") and isinstance(ins.frd, int) and 0 <= ins.frd < n_fregs:
                last_frd = ins.frd

        _step_reg_and_env_state(bb[-1], reg_state, priv_info, fstate)


def _mutate_memop_aliasing(fstate, memop_addrs, rng, alias_prob=0.50):
    if not memop_addrs:
        return memop_addrs
    out = list(memop_addrs)
    recent_stores = []
    idx = 0
    for bb in fstate.instr_objs_seq:
        for ins in bb:
            if is_placeholder(ins):
                continue
            s = ins.instr_str
            if (
                s in INSTRUCTIONS_BY_ISA_CLASS[ISAInstrClass.MEM]
                or s in INSTRUCTIONS_BY_ISA_CLASS[ISAInstrClass.MEM64]
                or s in INSTRUCTIONS_BY_ISA_CLASS[ISAInstrClass.MEMFPU]
                or s in INSTRUCTIONS_BY_ISA_CLASS[ISAInstrClass.MEMFPUD]
            ):
                addr = out[idx]
                align_bits = get_alignment_bits(s)
                width = 1 << align_bits
                if not is_instrstr_load(s):
                    recent_stores.append((addr, width))
                    if len(recent_stores) > 8:
                        recent_stores.pop(0)
                else:
                    if recent_stores and rng.random() < alias_prob:
                        st_addr, st_w = rng.choice(recent_stores)
                        aligned = (st_addr >> align_bits) << align_bits
                        if align_bits < 2 and st_w >= 4 and rng.random() < 0.45:
                            off = rng.randrange(0, st_w, width)
                            cand = ((st_addr >> 2) << 2) + off
                        else:
                            cand = aligned
                        if 0 <= cand and cand + width < fstate.memsize and fstate.memview_blacklist.is_mem_range_free(cand, cand + width):
                            out[idx] = cand
                idx += 1
    return out


def build_and_resolve_mutated_program(
    design_name,
    base_desc,
    mut_steps,
    unique_eval_seed,
    apply_theta_fn,
    check_pc_spike_again=True,
):
    memsize, base_seed, base_num_bbs, base_auth_priv, base_theta, exact_base = base_desc
    apply_theta_fn(np.asarray(base_theta, dtype=np.float64), exact_baseline=exact_base)

    fork_steps = [st for st in mut_steps if st["kind"] in ("fork", "combo")]
    post_steps = [st for st in mut_steps if st["kind"] in ("splice", "hazard", "data", "combo")]

    random.seed(base_seed)
    fstate = FuzzerState(
        get_design_boot_addr(design_name),
        design_name,
        memsize,
        base_seed,
        base_num_bbs,
        base_auth_priv,
    )

    while True:
        fstate.reset()
        gen_initial_basic_block(fstate, SPIKE_STARTADDR)
        fstate.saved_reg_states.append(fstate.intregpickstate.save_curr_state())
        fstate.memview.alloc_mem_range(fstate.next_bb_addr, fstate.next_bb_addr + BASIC_BLOCK_MIN_SPACE)
        gen_random_data_block(fstate)
        alloc_final_basic_block(fstate)
        if not alloc_context_saver_bb(fstate):
            continue
        fstate.memstorestate.init_store_locations(fstate.num_store_locations, fstate.memview)

        active_forks = []
        cur_target_bbs = fstate.nmax_bbs
        for fst in fork_steps:
            cut_bb = max(2, min(max(3, cur_target_bbs - 2), int(round(fst["cut_ratio"] * cur_target_bbs))))
            suffix_bbs = int(fst.get("suffix_bbs", 36))
            new_cap = min(180, cut_bb + suffix_bbs)
            active_forks.append((cut_bb, fst, new_cap))
            cur_target_bbs = new_cap
        active_forks.sort(key=lambda x: x[0])
        fork_ptr = 0

        while True:
            if fork_ptr < len(active_forks) and len(fstate.instr_objs_seq) >= active_forks[fork_ptr][0]:
                _, fst, new_cap = active_forks[fork_ptr]
                fork_ptr += 1
                apply_theta_fn(np.asarray(fst["theta"], dtype=np.float64), exact_baseline=False)
                random.seed(int(fst["seed"]))
                if fst.get("unlock_priv", False) and design_name != "picorv32" and not ("vexriscv" in design_name and is_forbid_vexriscv_csrs()):
                    fstate.authorize_privileges = True
                fstate.nmax_bbs = max(len(fstate.instr_objs_seq) + 8, new_cap)
                _refresh_pick_weights(fstate)

            gen_basicblock(fstate)
            if fstate.next_bb_addr is None:
                break
            fstate.saved_reg_states.append(fstate.intregpickstate.save_curr_state())
            if (
                (fstate.nmax_bbs is not None and len(fstate.instr_objs_seq) >= fstate.nmax_bbs)
                or fstate.memview.get_allocated_ratio() >= LIMIT_MEM_SATURATION_RATIO
                or fstate.has_reached_max_instr_num()
            ):
                break
            fstate.memview.alloc_mem_range(fstate.next_bb_addr, fstate.next_bb_addr + BASIC_BLOCK_MIN_SPACE)

        if pop_last_bbs_to_connect_with_final_block(fstate):
            break

    do_alias = False
    for pst in post_steps:
        mrng = random.Random(int(pst["seed"]) ^ 0xA5A55A5A)
        kind = pst["kind"]
        intensity = float(pst.get("intensity", 0.38))
        if kind in ("data", "combo", "hazard"):
            d_rate = min(0.80, intensity + 0.20) if kind in ("data", "combo") else 0.40
            _mutate_data_arrays(fstate, mrng, rate=d_rate)
        if kind in ("hazard", "combo"):
            _mutate_ir_hazards(fstate, mrng, rate=intensity)
            do_alias = True
        if kind in ("splice", "combo"):
            _splice_stress_blocks(fstate, mrng)

    fstate.final_bb = finalblock(fstate, fstate.design_name)
    fstate.memview_blacklist = MemoryView(fstate.memsize)
    blacklist_changing_instructions(fstate)
    blacklist_final_block(fstate)
    blacklist_context_setter(fstate)

    memop_addrs = gen_memop_addrs(fstate)
    if do_alias and post_steps:
        arng = random.Random(int(post_steps[-1]["seed"]) ^ 0x5A5AA5A5)
        if arng.random() < 0.6:
            memop_addrs = _mutate_memop_aliasing(fstate, memop_addrs, arng, alias_prob=0.55)

    fstate.producer_id_to_tgtaddr, fstate.producer_id_to_noreloc_spike = gen_producer_id_to_tgtaddr(fstate, memop_addrs)

    # Re-run Spike resolution so control and memory offsets re-entangle under the mutated prefix
    fstate.randseed = int(unique_eval_seed)
    expected_regvals = spike_resolution(fstate, check_pc_spike_again)
    rtl_elfpath = gen_elf_from_bbs(fstate, False, "rtl", fstate.instance_to_str(), fstate.design_base_addr)
    return fstate, rtl_elfpath, expected_regvals
