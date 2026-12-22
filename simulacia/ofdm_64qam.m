function [ber, numBits] = ofdm_64qam(EbNo, maxNumErrs, maxNumBits, varargin)
% OFDM_64QAM  OFDM simulacia pre 64-QAM - v bertool zadajte Function name: ofdm_64qam
[ber, numBits] = ofdm_core(EbNo, maxNumErrs, maxNumBits, 64, varargin{:});
end
