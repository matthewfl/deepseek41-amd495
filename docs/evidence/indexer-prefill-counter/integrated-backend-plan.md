# Integrated host-dispatch smoke

`bench/indexer_prefill_backend.cpp` is HOSTONLY: publicGGML API creates oneindexerscoregraph, allocated/executed by currentbuiltbackend. It includes no scorerTU, no manualkernelinstantiation, and no copy ofpolicyhelper. It unsetsindexerpolicyflags beforefirstcompute, then sets existingCACHE_B=0 beforesecondcompute on SAMEgraph, with graphcapturedisabled soactualdispatchreevaluatespolicy. Expectedkerneltrace first `<true,true,false>`,second `<true,false,false>`; numericalpasswithoutactualtraceisnotpolicyselectionproof.

Inputs/shape matchqualifiedprivatecontrol: T2048,N65536,H32,D128,ratio2,start129024,F32queries,F16keys/diversedyadicdata. All134,217,728scorewordsbitexact,wholefinite/causalmaskchecks,64independentFP64spots. Memorydiagonly:587MBGPU,~1.1GBhostreferenceinput/output; notproductionadmission.

Preparedcompileargarray `~/.cache/ds41-runs/indexer-prefill-backend/compile-plan.json` usescurrentmaininclude/librarypaths withRPATH, noHIPcompile. Waitrootandnativeprivatebuildrelease; compileunderexistingflock. RootauthorizesGPUexecutionseparately. Mustrecordactualbackendhashafterrootbuildterminal andbeforetest; do notlinkoldfrozenpolicybackend.
