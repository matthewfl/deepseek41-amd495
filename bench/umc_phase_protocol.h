#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <string>
#include <unistd.h>
inline FILE *umc_protocol_output=nullptr;
inline void umc_protocol_init(){assert(getuid()==1001&&geteuid()==1001);umc_protocol_output=fdopen(dup(STDOUT_FILENO),"w");assert(umc_protocol_output);assert(dup2(STDERR_FILENO,STDOUT_FILENO)>=0);setvbuf(stdout,nullptr,_IONBF,0);setvbuf(umc_protocol_output,nullptr,_IONBF,0);}
inline void umc_wait(const char*type,const std::string&phase){char line[4096];assert(fgets(line,sizeof(line),stdin));std::string s(line);assert(s.find("\"type\"")!=std::string::npos&&s.find(std::string("\"")+type+"\"")!=std::string::npos&&s.find("\"phase\"")!=std::string::npos&&s.find("\""+phase+"\"")!=std::string::npos);}
inline void umc_ready(const std::string&phase,const std::string&fields=""){fprintf(umc_protocol_output,"{\"type\":\"READY\",\"phase\":\"%s\"%s%s}\n",phase.c_str(),fields.empty()?"":",",fields.c_str());umc_wait("GO",phase);}
inline void umc_done(const std::string&phase,const std::string&fields){fprintf(umc_protocol_output,"{\"type\":\"DONE\",\"phase\":\"%s\",%s}\n",phase.c_str(),fields.c_str());umc_wait("ACK",phase);}
inline void umc_pass(const std::string&fields=""){fprintf(umc_protocol_output,"{\"type\":\"PASS\"%s%s}\n",fields.empty()?"":",",fields.c_str());}
