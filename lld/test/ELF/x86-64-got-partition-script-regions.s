# REQUIRES: x86
## Split sections and GOT partitions inherit the parent output section's ALIGN
## and VMA/LMA memory regions.
# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/test.s -o %t/test.o
# RUN: ld.lld -T %t/lds -pie --got-partition-threshold=0x40000 %t/test.o -o %t.exe -Map=%t.map
# RUN: llvm-objdump --no-print-imm-hex -d %t.exe | FileCheck %s --check-prefix=DISASM
# RUN: FileCheck %s --check-prefix=MAP < %t.map
# RUN: llvm-readobj -l %t.exe | FileCheck %s --check-prefix=PHDR

# DISASM:      Disassembly of section .ltext:
# DISASM-EMPTY:
# DISASM-NEXT: <_start>:
# DISASM-NEXT:   {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x41d48

# DISASM:      Disassembly of section .ltext.1:
# DISASM-EMPTY:
# DISASM-NEXT: <_start_2>:
# DISASM-NEXT:   {{.*}}movq{{.*}}(%rip), %rax{{.*}}# 0x81d48

# DISASM:      Disassembly of section .ltext.2:
# DISASM-EMPTY:
# DISASM-NEXT: <_start_3>:
# DISASM-NEXT:   {{.*}}leaq{{.*}}(%rip), %rax{{.*}}<foo>

# MAP:         10000 {{.*}} 30d47 65536 .ltext
# MAP:         41d48 {{.*}} 8 8 .got.ltext.0
# MAP:         50000 {{.*}} 30d47 65536 .ltext.1
# MAP:         81d48 {{.*}} 8 8 .got.ltext.1
# MAP:         90000 {{.*}} 30d47 65536 .ltext.2

# PHDR:      ProgramHeaders [
# PHDR:        ProgramHeader {
# PHDR:          Type: PT_LOAD
# PHDR:          VirtualAddress: 0x10000
# PHDR:          PhysicalAddress: 0x10000000
# PHDR:          FileSize: 200007
# PHDR:          Flags [
# PHDR-NEXT:       PF_R
# PHDR-NEXT:       PF_X
# PHDR:        ProgramHeader {
# PHDR:          Type: PT_LOAD
# PHDR:          VirtualAddress: 0x41D48
# PHDR:          PhysicalAddress: 0x10030D48
# PHDR:          Flags [
# PHDR-NEXT:       PF_R
# PHDR-NEXT:       PF_W
# PHDR:        ProgramHeader {
# PHDR:          Type: PT_LOAD
# PHDR:          VirtualAddress: 0x50000
# PHDR:          PhysicalAddress: 0x10040000
# PHDR:          FileSize: 200007
# PHDR:          Flags [
# PHDR-NEXT:       PF_R
# PHDR-NEXT:       PF_X
# PHDR:        ProgramHeader {
# PHDR:          Type: PT_LOAD
# PHDR:          VirtualAddress: 0x81D48
# PHDR:          PhysicalAddress: 0x10070D48
# PHDR:          Flags [
# PHDR-NEXT:       PF_R
# PHDR-NEXT:       PF_W
# PHDR:        ProgramHeader {
# PHDR:          Type: PT_LOAD
# PHDR:          VirtualAddress: 0x90000
# PHDR:          PhysicalAddress: 0x10080000
# PHDR:          FileSize: 200007
# PHDR:          Flags [
# PHDR-NEXT:       PF_R
# PHDR-NEXT:       PF_X

#--- lds
MEMORY {
  ALL (rwx)  : ORIGIN = 0x10000, LENGTH = 0x10000000
  ROM (r)    : ORIGIN = 0x10000000, LENGTH = 0x10000000
}

SECTIONS {
  .ltext : ALIGN(0x10000) { *(.text .text.*) } > ALL AT > ROM
  .data : { *(.data) } > ALL
}

#--- test.s
.section .text.01, "axl", @progbits
.globl _start
_start:
  movq foo@GOTPCREL(%rip), %rax
  .space 200000

.section .text.02, "axl", @progbits
.globl _start_2
_start_2:
  movq foo@GOTPCREL(%rip), %rax
  .space 200000

.section .text.03, "axl", @progbits
.globl _start_3
_start_3:
  movq foo@GOTPCREL(%rip), %rax
  .space 200000

.section .data, "aw", @progbits
.globl foo
foo:
  .quad 0
