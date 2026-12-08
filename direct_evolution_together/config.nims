# begin Nimble config (version 2)
when withDir(thisDir(), system.fileExists("nimble.paths")):
  include "nimble.paths"
# end Nimble config

switch("define", "release")
--opt:speed
--pass_c:"-O3"
# Foreign Python threads (evo_worker, Django workers) allocate & mutate shared island state
# that Nim's ticker_thread / main thread later evicts or clears; use the process-global
# thread-safe system allocator rather than Nim's thread-local TLSF MemRegions.
switch("define", "useMalloc")
