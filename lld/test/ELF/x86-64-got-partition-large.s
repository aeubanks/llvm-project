# REQUIRES: x86
## Split large executable sections across multiple GOT partitions when their
## accumulated size exceeds the threshold, routing each chunk to its partition
## and creating a PT_GNU_RELRO segment per partition.
# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o
# RUN: ld.lld -pie --got-partition-threshold=0x4000 -z max-page-size=4096 %t.o -o %t.exe -Map=%t.map
# RUN: llvm-objdump --no-print-imm-hex -d %t.exe | FileCheck %s --check-prefix=DISASM
# RUN: FileCheck %s --check-prefix=MAP < %t.map
# RUN: llvm-readelf -l %t.exe | FileCheck %s --check-prefix=PHDR

# DISASM:      Disassembly of section .ltext:
# DISASM-EMPTY:
# DISASM-NEXT: <_start>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x5a30
# DISASM:      <_start_2>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x95a8
# DISASM:      <_start_3>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0xd110
# DISASM:      <_start_4>:
# DISASM-NEXT: {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0xd110

# MAP:         .ltext
# MAP-NOT:     <internal>:(.got.ltext.0)
# MAP:         {{.*}}:(.ltext.01)
# MAP:         .got.ltext.0
# MAP:         {{.*}} 8 {{.*}} <internal>:(.got.ltext.0)
# MAP:         .ltext.1
# MAP:         {{.*}}:(.ltext.02)
# MAP:         .got.ltext.1
# MAP:         {{.*}} 8 {{.*}} <internal>:(.got.ltext.1)
# MAP:         .ltext.2
# MAP:         {{.*}}:(.ltext.03)
# MAP:         .got.ltext.2
# MAP:         {{.*}} 8 {{.*}} <internal>:(.got.ltext.2)
# MAP:         .ltext.3
# MAP:         {{.*}}:(.ltext.04)

# PHDR:      GNU_RELRO      {{.*}} 0x00000000000024c0 0x00000000000024c0 0x0000d0 0x000b40 R   0x1
# PHDR-NEXT: GNU_RELRO      {{.*}} 0x0000000000005a30 0x0000000000005a30 0x000008 0x000008 R   0x1
# PHDR-NEXT: GNU_RELRO      {{.*}} 0x00000000000095a8 0x00000000000095a8 0x000008 0x000008 R   0x1
# PHDR-NEXT: GNU_RELRO      {{.*}} 0x000000000000d110 0x000000000000d110 0x000008 0x000008 R   0x1

## 5273 + 7015 == 0x3000 (maxChunkSize), but aligning .ltext.02 to 16 pushes
## the combined size to 5280 + 7015 > 0x3000, triggering a split.
.section .ltext.01, "axl", @progbits
.globl _start
_start:
  movq foo@GOTPCREL(%rip), %rax
  .space 5266

.section .ltext.02, "axl", @progbits
.balign 16
.globl _start_2
_start_2:
  movq foo@GOTPCREL(%rip), %rax
  .space 7008

.section .ltext.03, "axl", @progbits
.globl _start_3
_start_3:
  movq foo@GOTPCREL(%rip), %rax
  .space 7000

.section .ltext.04, "axl", @progbits
.globl _start_4
_start_4:
  movq foo@GOTPCREL(%rip), %rax
  .space 20000

.section .ldata, "awl", @progbits
.globl foo
foo:
  .quad 0
