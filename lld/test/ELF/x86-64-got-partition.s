# REQUIRES: x86
## Basic x86-64 GOT partitioning: out-of-range relocations from .ltext use a
## page-separated .got.ltext.0 partition, in-range GOTPCRELX in .text still
## relaxes, GOTOFF64 in .ltext is relative to the primary .got.plt, and output
## sections with non-ISD commands are skipped. R_X86_64_CODE_4_GOTPCRELX uses the
## partition both when relaxation is undone and when it is never relaxed.

# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/test.s -o %t/test.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/dso.s -o %t/dso.o
# RUN: ld.lld -shared %t/dso.o -o %t/dso.so
# RUN: ld.lld -T %t/lds -pie %t/test.o %t/dso.so -o %t/exe -Map=%t/map
# RUN: llvm-objdump --no-print-imm-hex -d %t/exe | FileCheck %s --check-prefix=DISASM
# RUN: llvm-readelf -lS -r -x .got.ltext.0 %t/exe | FileCheck %s --check-prefix=ELF-PIE
# RUN: FileCheck %s --check-prefix=MAP < %t/map
# RUN: ld.lld -T %t/lds %t/test.o %t/dso.o -o %t/nopie
# RUN: llvm-readelf -x .got.ltext.0 %t/nopie | FileCheck %s --check-prefix=HEX-NOPIE

## Relocatable output is not partitioned.
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/split.s -o %t/split.o
# RUN: ld.lld -r --got-partition-threshold=0x4000 %t/split.o -o %t/reloc.o
# RUN: llvm-readelf -S %t/reloc.o | FileCheck %s --check-prefix=RELOC

## Orphan .ltext sections split and keep chunks and .got.ltext.0 ordered together.
# RUN: ld.lld -T %t/orphan.lds -pie --got-partition-threshold=0x4000 %t/split.o -o %t/orphan -Map=%t/orphan.map
# RUN: llvm-objdump --no-print-imm-hex -d %t/orphan | FileCheck %s --check-prefix=ORPHAN-DISASM
# RUN: FileCheck %s --check-prefix=ORPHAN-MAP < %t/orphan.map

## Output sections from OVERWRITE_SECTIONS are also partitioned.
# RUN: ld.lld --fatal-warnings -T %t/overwrite.lds -pie --got-partition-threshold=0x4000 \
# RUN:   -z max-page-size=4096 %t/split.o -o %t/overwrite
# RUN: llvm-readelf -S %t/overwrite | FileCheck %s --check-prefix=OVERWRITE-SEC
# RUN: llvm-objdump -d %t/overwrite | FileCheck %s --check-prefix=OVERWRITE-DISASM

## Without a SECTIONS command, -z separate-* starts the GOT partition and the next
## chunk on new pages.
# RUN: ld.lld -pie --no-relax -z separate-code -z max-page-size=4096 \
# RUN:   --got-partition-threshold=0x4000 %t/split.o -o %t/sep
# RUN: llvm-readelf -lS %t/sep | FileCheck %s --check-prefix=SEP
# RUN: ld.lld -pie --no-relax -z separate-loadable-segments -z max-page-size=4096 \
# RUN:   --got-partition-threshold=0x4000 %t/split.o -o %t/sep-load
# RUN: llvm-readelf -lS %t/sep-load | FileCheck %s --check-prefix=SEP

## ICF runs before partitioning, so identical sections are folded even if they
## would be in different pieces, and folded sections don't count towards piece
## sizes. Here the two .ltext sections are folded and .ltext isn't split.
# RUN: ld.lld -pie --icf=all --got-partition-threshold=0x4000 %t/split.o -o %t/icf
# RUN: llvm-readelf -S -s %t/icf | FileCheck %s --check-prefix=ICF

## With --emit-relocs, each piece with relocations gets its own relocation
## section whose sh_info refers to that piece, even after pieces without
## relocations.
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/no-reloc.s -o %t/no-reloc.o
# RUN: ld.lld -pie --emit-relocs --got-partition-threshold=0x4000 %t/no-reloc.o %t/split.o -o %t/emit
# RUN: llvm-readelf -S -r %t/emit | FileCheck %s --check-prefix=EMIT
# RUN: ld.lld -pie -O2 --emit-relocs --got-partition-threshold=0x4000 %t/no-reloc.o %t/split.o -o %t/emit-o2
# RUN: llvm-readelf -S -r %t/emit-o2 | FileCheck %s --check-prefix=EMIT

# DISASM:      Disassembly of section .ltext:
# DISASM-EMPTY:
# DISASM-NEXT: <_start>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#%x, GOT_FOO:]]
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %r16{{.*}}# 0x[[#GOT_FOO]]
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %r16{{.*}}# 0x[[#%x, GOT_PREEMPT:]]
# DISASM-EMPTY:
# DISASM-NEXT: <_start_2>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#GOT_FOO]]
# DISASM-NEXT: {{.*}}pushq{{.*}}(%rip){{.*}}# 0x[[#%x, GOT_UNRELAX:]]
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#GOT_PREEMPT]]
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#%x, GOT_ABS:]]
## foo (0x80010020) - .got.plt (0x80010110) = -240.
# DISASM-NEXT: {{.*}}movabsq $-240, %rax
## A GOTPCREL with addend 0 (not -4) loads the high 32 bits of the GOT entry.
# DISASM-NEXT: {{.*}}movl{{.*}}(%rip), %eax{{.*}}# 0x[[#GOT_FOO+4]]

# DISASM:      Disassembly of section .text.2:
# DISASM-EMPTY:
# DISASM-NEXT: <bar>:
# DISASM-NEXT: {{.*}}leaq{{.*}}(%rip), %rax{{.*}}<foo>

## Check that .got.ltext.0 does not share a page with .ltext, and .ltext.non_isd
## (which contains a symbol assignment) has no GOT partition.
# ELF-PIE:      .ltext         PROGBITS 0000000000010000 001000 000042 00 AXl
# ELF-PIE-NEXT: .got.ltext.0   PROGBITS 0000000000011048 001048 000020 00 WAl
# ELF-PIE-NEXT: .ltext.non_isd PROGBITS
# ELF-PIE-NOT:  .got.ltext.non_isd
# ELF-PIE:      .got.plt       PROGBITS 0000000080010110

# ELF-PIE:      LOAD 0x001000 0x0000000000010000 0x0000000000010000 0x000042 0x000042 R E
# ELF-PIE-NEXT: LOAD 0x001048 0x0000000000011048 0x0000000000011048 0x000020 0x000020 RW

# ELF-PIE:      Relocation section '.rela.dyn' {{.*}} contains 3 entries:
# ELF-PIE:      0000000000011050 {{.*}} R_X86_64_RELATIVE 80010028
# ELF-PIE-NEXT: 0000000000011060 {{.*}} R_X86_64_RELATIVE 80010020
# ELF-PIE-NEXT: 0000000000011048 {{.*}} R_X86_64_GLOB_DAT 0000000000000000 preempt + 0

# ELF-PIE:      Hex dump of section '.got.ltext.0':
# ELF-PIE-NEXT: 0x00011048 00000000 00000000 00000000 00000000
# ELF-PIE-NEXT: 0x00011058 42000000 00000000 00000000 00000000

# MAP:         .ltext
# MAP:         {{.*}}test.o:(.text.01)
# MAP:         {{.*}} 20 {{.*}} <internal>:(.got.ltext.0)

# HEX-NOPIE:      Hex dump of section '.got.ltext.0':
# HEX-NOPIE-NEXT: 0x00011048 28000180 00000000 42000000 00000000
# HEX-NOPIE-NEXT: 0x00011058 20000180 00000000 30000180 00000000

# RELOC:     .ltext
# RELOC-NOT: .ltext.1
# RELOC-NOT: .got.ltext

# ORPHAN-DISASM:      Disassembly of section .ltext:
# ORPHAN-DISASM-EMPTY:
# ORPHAN-DISASM-NEXT: <_start>:
# ORPHAN-DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#%x, ORPHAN_GOT:]]
# ORPHAN-DISASM:      Disassembly of section .ltext.1:
# ORPHAN-DISASM-EMPTY:
# ORPHAN-DISASM-NEXT: <_start_2>:
# ORPHAN-DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x[[#ORPHAN_GOT]]

# ORPHAN-MAP:      .ltext
# ORPHAN-MAP-NEXT: {{.*}}:(.ltext)
# ORPHAN-MAP-NEXT: _start
# ORPHAN-MAP-NEXT: {{.*}} 8 8 .got.ltext.0
# ORPHAN-MAP-NEXT: {{.*}} 8 {{.*}} <internal>:(.got.ltext.0)
# ORPHAN-MAP-NEXT: .ltext.1
# ORPHAN-MAP-NEXT: {{.*}}:(.ltext)

# OVERWRITE-SEC:      .ltext       PROGBITS
# OVERWRITE-SEC-NEXT: .got.ltext.0 PROGBITS
# OVERWRITE-SEC-NEXT: .ltext.1     PROGBITS

# OVERWRITE-DISASM:      Disassembly of section .ltext:
# OVERWRITE-DISASM-EMPTY:
# OVERWRITE-DISASM-NEXT: <_start>:
# OVERWRITE-DISASM:      Disassembly of section .ltext.1:
# OVERWRITE-DISASM-EMPTY:
# OVERWRITE-DISASM-NEXT: <_start_2>:

# SEP:      .ltext       PROGBITS 0000000000003000 [[#%.3x, OFF:]]000 001b5f 00 AXl
# SEP-NEXT: .got.ltext.0 PROGBITS 0000000000005000 [[#%.3x, OFF + 2]]000 000008 00 WAl
# SEP-NEXT: .ltext.1     PROGBITS 0000000000006000 [[#%.3x, OFF + 3]]000 001b5f 00 AXl

# SEP:      LOAD 0x[[#%.3x, OFF]]000 0x0000000000003000 0x0000000000003000 0x001b5f 0x001b5f R E
# SEP-NEXT: LOAD 0x[[#%.3x, OFF + 2]]000 0x0000000000005000 0x0000000000005000 0x000008 0x000008 RW
# SEP-NEXT: LOAD 0x[[#%.3x, OFF + 3]]000 0x0000000000006000 0x0000000000006000 0x002000 0x002000 R E

# ICF:      .ltext       PROGBITS 0000000000004388 000388 001b5f 00 AXl
# ICF-NEXT: .got.ltext.0 PROGBITS
# ICF-NOT:  .ltext.1
# ICF:      0000000000004388 0 NOTYPE GLOBAL DEFAULT [[#]] _start{{$}}
# ICF:      0000000000004388 0 NOTYPE GLOBAL DEFAULT [[#]] _start_2{{$}}

# EMIT:      [{{ *}}[[#LTEXT2:]]] .ltext.2      PROGBITS
# EMIT:      [{{ *}}[[#LTEXT3:]]] .ltext.3      PROGBITS
# EMIT-NOT:  .rel{{a?}}.ltext
# EMIT:      .rela.ltext.2 RELA 0000000000000000 {{.*}} I [[#]] [[#LTEXT2]] 8
# EMIT-NEXT: .rela.ltext.3 RELA 0000000000000000 {{.*}} I [[#]] [[#LTEXT3]] 8
# EMIT:      Relocation section '.rela.ltext.2' {{.*}} contains 1 entries:
# EMIT-NEXT: Offset
# EMIT-NEXT: {{.*}} R_X86_64_REX_GOTPCRELX {{.*}} foo - 4
# EMIT:      Relocation section '.rela.ltext.3' {{.*}} contains 1 entries:
# EMIT-NEXT: Offset
# EMIT-NEXT: {{.*}} R_X86_64_REX_GOTPCRELX {{.*}} foo - 4

#--- lds
SECTIONS {
  .ltext 0x10000 : { *(.text.01) }
  .ltext.non_isd : { sym = .; *(.ltext.non_isd) }
  .text.2 0x80010000 : { *(.text.02) }
  .text.3 0x80010020 : { *(.text.03) }
}

#--- test.s
.globl abs_sym
abs_sym = 0x42

.section .text.01, "axl"
.globl _start
_start:
  movq foo@GOTPCREL(%rip), %rax
  movq foo@GOTPCREL(%rip), %r16
  movq preempt@GOTPCREL(%rip), %r16
.globl _start_2
_start_2:
  movq foo@GOTPCREL(%rip), %rax
  pushq unrelax@GOTPCREL(%rip)
  movq preempt@GOTPCREL(%rip), %rax
  movq abs_sym@GOTPCREL(%rip), %rax
  movabsq $foo@GOTOFF, %rax
  movl foo@GOTPCREL+4(%rip), %eax

.section .ltext.non_isd, "axl"
  ret

.section .text.02, "ax"
.globl bar
bar:
  movq foo@GOTPCREL(%rip), %rax

.section .text.03, "ax"
.globl foo
foo:
  .quad 0
.globl unrelax
unrelax:
  .quad 0

#--- dso.s
.globl preempt
preempt:
  .quad 0

#--- orphan.lds
SECTIONS {
  .text 0x10000 : { *(.text*) }
  .got 0x11000 : { *(.got*) }
  .data 0x12000 : { *(.data*) }
  . = 0x90000000;
}

#--- overwrite.lds
SECTIONS {
  .ltext : { *(.ltext.none) }
}
OVERWRITE_SECTIONS {
  .ltext : { *(.ltext) }
}

#--- split.s
.section .ltext, "axl", @progbits, unique, 1
.globl _start
_start:
  movq foo@GOTPCREL(%rip), %rax
  .space 7000

.section .ltext, "axl", @progbits, unique, 2
.globl _start_2
_start_2:
  movq foo@GOTPCREL(%rip), %rax
  .space 7000

.section .data, "aw", @progbits
.globl foo
foo:
  .quad 0

#--- no-reloc.s
.section .ltext, "axl", @progbits, unique, 1
  .space 7000
.section .ltext, "axl", @progbits, unique, 2
  .space 7000
